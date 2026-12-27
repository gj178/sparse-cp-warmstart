"""W16: per-path compact GRU32 experts distilled from inherited single-cell teachers."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

from .w8_poly_train import ResidualGRU, build_tables, mises_crystal
from .w9_student import CompactGRU
from .w12_normalize import ROOT, records

SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
PATHS = ["tension", "compression", "shear"]
TMAX = 25
STRIDE = 4
W16 = ROOT / "results/polycrystal_w16"
DATA = ROOT / "data_polycrystal_w16"


def sha(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): d.update(b)
    return d.hexdigest()


def fit_normalizer(path: str) -> dict[str, Any]:
    s1 = np.zeros(30, np.float64); s2 = np.zeros(30, np.float64); t1 = np.zeros(6, np.float64); t2 = np.zeros(6, np.float64); n = 0; prov = []
    for r in records():
        if r["role"] != "train" or r["path_key"] != path: continue
        with h5py.File(ROOT / r["hdf5"], "r") as h:
            tr = h["trajectories"][r["trajectory_id"]]
            for t in range(tr["input_raw"].shape[0]):
                x = tr["input_raw"][t].reshape(-1, 30).astype(np.float64); y = tr["target_raw"][t].reshape(-1, 6).astype(np.float64)
                s1 += x.sum(0); s2 += (x * x).sum(0); t1 += y.sum(0); t2 += (y * y).sum(0); n += len(x)
        prov.append({"rve_id": r["rve_id"], "hdf5": r["hdf5"], "sha256": r["sha256"]})
    m = s1 / n; s = np.sqrt(np.maximum(s2 / n - m * m, 0)); tm = t1 / n; ts = np.sqrt(np.maximum(t2 / n - tm * tm, 0))
    norm = {"version": f"polycrystal_w16_{path}_train_only_v1", "path_key": path, "fit_rve_ids": ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"], "rows": int(n), "input_mean": m.tolist(), "input_scale": s.tolist(), "target_mean": tm.tolist(), "target_scale": ts.tolist(), "provenance": prov, "excluded_roles": ["validation", "calibration", "final"]}
    DATA.mkdir(parents=True, exist_ok=True); p = DATA / f"normalizer_{path}.json"; p.write_text(json.dumps(norm, indent=2) + "\n"); return norm


def load_path(path: str, role: str, norm: dict, device: torch.device):
    xs, ys = [], []
    for r in records():
        if r["role"] != role or r["path_key"] != path: continue
        with h5py.File(ROOT / r["hdf5"], "r") as h:
            tr = h["trajectories"][r["trajectory_id"]]; raw, tar = tr["input_raw"][:], tr["target_raw"][:]
        t, e, ip, _ = raw.shape
        x = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30)[::STRIDE]; y = tar.transpose(1, 2, 0, 3).reshape(e * ip, t, 6)[::STRIDE]
        xs.append(x); ys.append(y)
    xr = np.concatenate(xs); yr = np.concatenate(ys)
    xm, sx, ym, sy = [np.asarray(norm[k], np.float32) for k in ("input_mean", "input_scale", "target_mean", "target_scale")]
    return torch.from_numpy(((xr - xm) / sx).astype(np.float32)).to(device), torch.from_numpy(((yr - ym) / sy).astype(np.float32)).to(device), xr


def teacher_targets(xraw: np.ndarray, norm_new: dict, device: torch.device) -> torch.Tensor:
    old = json.loads((ROOT / "data_processed/online_v3/normalizer_v3.json").read_text())
    xm, sx = [np.asarray(old[k], np.float32) for k in ("input_mean", "input_scale")]
    ym, sy = [np.asarray(old[k], np.float32) for k in ("target_mean", "target_scale")]
    oldx = torch.from_numpy(((xraw - xm) / sx).astype(np.float32)).to(device); ym = torch.tensor(ym, device=device); sy = torch.tensor(sy, device=device)
    accum = torch.zeros((len(oldx), TMAX, 6), device=device)
    for seed in SEEDS:
        obj = torch.load(ROOT / f"models/online_consistent_v3/cubic_seed{seed}/gru64.pt", map_location="cpu", weights_only=False)
        m = ResidualGRU(); m.load_state_dict(obj["state_dict"]); m.to(device).eval()
        with torch.no_grad():
            for st in range(0, len(oldx), 256): accum[st:st + 256] += m(oldx[st:st + 256])
        del m
    raw = accum / 5 * sy + ym
    return (raw - torch.tensor(norm_new["target_mean"], device=device)) / torch.tensor(norm_new["target_scale"], device=device)


def train(path: str, seed: int, epochs: int = 90, patience: int = 15, batch: int = 128) -> dict[str, Any]:
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); norm = json.loads((DATA / f"normalizer_{path}.json").read_text())
    xtr, ytr, xraw = load_path(path, "train", norm, device); xv, yv, _ = load_path(path, "validation", norm, device); soft = teacher_targets(xraw, norm, device)
    ym = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device); ys = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)
    xm_t = torch.tensor(norm["input_mean"], dtype=torch.float32, device=device); xs_t = torch.tensor(norm["input_scale"], dtype=torch.float32, device=device)
    sm_np, sp_np, sgn_np, _, qs_np = build_tables(); sm = torch.tensor(sm_np, device=device); sp = torch.tensor(sp_np, dtype=torch.long, device=device); sgn = torch.tensor(sgn_np, device=device)
    ident = next(i for i, q in enumerate(qs_np) if np.allclose(q, np.eye(3)))
    qgen = torch.Generator(device=device); qgen.manual_seed(seed + 92001)
    md_rms = max(float(torch.sqrt(torch.mean(mises_crystal(ytr * ys + ym) ** 2)).item()), 1e-6)

    def rotate_tensor(v, q): return torch.einsum("bij,btj->bti", sm[q], v)

    def rotate_eng(v, q):
        t = torch.cat([v[..., :3], v[..., 3:] / 2], -1); r = rotate_tensor(t, q)
        return torch.cat([r[..., :3], r[..., 3:] * 2], -1)

    def augment(x, y):
        b, t, _ = x.shape; q = torch.randint(0, 24, (b,), generator=qgen, device=device); q[: b // 2] = ident
        raw = x * xs_t + xm_t; ps = rotate_tensor(raw[..., :6], q); cur = rotate_eng(raw[..., 6:12], q); dd = rotate_eng(raw[..., 12:18], q)
        sv = raw[..., 18:30].gather(2, sp[q].view(b, 1, 12).expand(b, t, 12)) * sgn[q].view(b, 1, 12)
        xx = torch.cat([(ps - xm_t[:6]) / xs_t[:6], (cur - xm_t[6:12]) / xs_t[6:12], (dd - xm_t[12:18]) / xs_t[12:18], (sv - xm_t[18:30]) / xs_t[18:30]], -1)
        yy = (rotate_tensor(y * ys + ym, q) - ym) / ys
        return xx, yy

    def valmetrics(model):
        model.eval()
        with torch.no_grad():
            p = model(xv) * ys + ym; t = yv * ys + ym; d = p - t
            return {"component_RMSE_MPa": float(torch.sqrt(torch.mean(d * d)).item()), "component_MAE_MPa": float(torch.mean(torch.abs(d)).item()), "max_abs_component_MPa": float(torch.max(torch.abs(d)).item()), "all_finite": bool(torch.isfinite(p).all().item())}

    model = CompactGRU(32).to(device); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=4)
    best = float("inf"); best_epoch = 0; best_metrics = {}; best_state = copy.deepcopy(model.state_dict()); bad = 0; hist = []; gen = torch.Generator(device=device); gen.manual_seed(seed + 91001); t0 = time.time(); n = len(xtr)
    for ep in range(1, epochs + 1):
        model.train(); order = torch.randperm(n, generator=gen, device=device); total = 0.; nb = 0
        for st in range(0, n, batch):
            ix = order[st:st + batch]; xb, yb = augment(xtr[ix], ytr[ix]); pred = model(xb)
            hard = torch.mean((pred - yb) ** 2); mres = torch.mean((mises_crystal(pred * ys + ym) - mises_crystal(yb * ys + ym)) ** 2) / (md_rms * md_rms)
            # Hard accepted targets dominate; cubic augmentation restores the
            # W9 recipe, with a small inherited-teacher regularizer.
            loss = hard + .15 * mres + .10 * torch.mean((pred - soft[ix]) ** 2); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); total += float(loss.item()); nb += 1
        mm = valmetrics(model); sched.step(mm["component_RMSE_MPa"]); row = {"epoch": ep, "train_loss": total / nb, "validation_component_RMSE_MPa": mm["component_RMSE_MPa"], "elapsed_s": time.time() - t0}; hist.append(row); print("W16_PATH_EPOCH", path, seed, json.dumps(row), flush=True)
        if mm["component_RMSE_MPa"] < best - 1e-7: best, best_epoch, best_metrics, bad = mm["component_RMSE_MPa"], ep, mm, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: bad += 1
        if bad >= patience: break
    model.load_state_dict(best_state); final = valmetrics(model); out = W16 / "training"; out.mkdir(parents=True, exist_ok=True); md = ROOT / "models/polycrystal_w16" / path / f"compact_gru32_seed{seed}"; md.mkdir(parents=True, exist_ok=True); mp = md / "student.pt"; normpath = DATA / f"normalizer_{path}.json"
    torch.save({"state_dict": model.state_dict(), "kind": "polycrystal_w16_path_expert_gru32", "path_key": path, "hidden": 32, "seed": seed, "best_epoch": best_epoch, "normalizer": str(normpath.relative_to(ROOT)).replace("\\", "/"), "normalizer_sha256": sha(normpath), "teacher_paths": [path], "teachers": "inherited single-cell five GRU64", "sequence_stride": STRIDE}, mp)
    pd.DataFrame(hist).to_csv(out / f"{path}_seed{seed}_history.csv", index=False, lineterminator="\n"); result = {"schema_version": "polycrystal_w16_path_expert_v1", "path_key": path, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "model": str(mp.relative_to(ROOT)).replace("\\", "/"), "model_sha256": sha(mp), "best_epoch": best_epoch, "epochs_run": len(hist), "elapsed_s": time.time() - t0, "validation": final, "train_sequences": len(xtr), "validation_sequences": len(xv), "normalizer": str(normpath.relative_to(ROOT)).replace("\\", "/"), "recipe": "hard accepted target MSE + 0.15 Mises mismatch + 0.10 inherited teacher soft MSE; cubic augmentation; per-path train-only normalizer"}
    (out / f"{path}_seed{seed}_metrics.json").write_text(json.dumps(result, indent=2) + "\n"); return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--path", choices=PATHS, action="append"); ap.add_argument("--seed", type=int, action="append"); ap.add_argument("--epochs", type=int, default=90); args = ap.parse_args()
    paths = args.path or PATHS
    for p in paths:
        fit_normalizer(p)
        for s in (args.seed or SEEDS):
            r = train(p, s, args.epochs); print("W16_PATH_DONE", json.dumps({"path": p, "seed": s, "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"], "validation": r["validation"]}), flush=True)
