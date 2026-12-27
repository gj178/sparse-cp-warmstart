"""W13 D10: five compact GRU32 seeds on four-family train-only multipath data."""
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
import torch.nn as nn

from .w8_poly_train import build_tables, mises_crystal
from .w9_student import CompactGRU
from .w12_normalize import OUT, ROOT, W12, records

SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
TMAX = 45
STRIDE = 4  # deterministic spatial sequence subsample: 1/4 of element/IP histories


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_role(role: str, norm: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    xm = np.asarray(norm["input_mean"], np.float32); xs = np.asarray(norm["input_scale"], np.float32)
    ym = np.asarray(norm["target_mean"], np.float32); ys = np.asarray(norm["target_scale"], np.float32)
    parts = []
    for row in records():
        if row["role"] != role:
            continue
        with h5py.File(ROOT / row["hdf5"], "r") as h:
            tr = h["trajectories"][row["trajectory_id"]]
            raw, tar = tr["input_raw"][:], tr["target_raw"][:]
        t, e, ip, _ = raw.shape
        x = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30)
        y = tar.transpose(1, 2, 0, 3).reshape(e * ip, t, 6)
        idx = np.arange(0, len(x), STRIDE)
        parts.append({"row": row, "x": ((x[idx] - xm) / xs).astype(np.float32), "y": ((y[idx] - ym) / ys).astype(np.float32), "full_sequences": len(x), "used_sequences": len(idx), "t": t})
    n = sum(len(p["x"]) for p in parts)
    xpad = np.zeros((n, TMAX, 30), np.float32); ypad = np.zeros((n, TMAX, 6), np.float32); mask = np.zeros((n, TMAX), bool)
    pos = 0; meta = []
    for p in parts:
        k, t = len(p["x"]), p["t"]; xpad[pos:pos + k, :t] = p["x"]; ypad[pos:pos + k, :t] = p["y"]; mask[pos:pos + k, :t] = True
        meta.append({"rve_id": p["row"]["rve_id"], "path_key": p["row"]["path_key"], "start": pos, "end": pos + k, "t": t, "full_sequences": p["full_sequences"], "used_sequences": k}); pos += k
    return torch.from_numpy(xpad).to(device), torch.from_numpy(ypad).to(device), torch.from_numpy(mask).to(device), meta


def train(seed: int, epochs: int = 70, patience: int = 12, batch: int = 128) -> dict[str, Any]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm_path = OUT / "normalizer_multipath_train_only_v1.json"; norm = json.loads(norm_path.read_text(encoding="utf-8"))
    xtr, ytr, mtr, train_meta = load_role("train", norm, device); xv, yv, mv, val_meta = load_role("validation", norm, device)
    ym = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device); ys = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)
    sm_np, sp_np, sgn_np, _, qs_np = build_tables(); sm = torch.tensor(sm_np, device=device); sp = torch.tensor(sp_np, dtype=torch.long, device=device); sgn = torch.tensor(sgn_np, device=device)
    ident = next(i for i, q in enumerate(qs_np) if np.allclose(q, np.eye(3))); gen = torch.Generator(device=device); gen.manual_seed(seed + 51001)
    # Training RMS of Mises increment for dimensionless loss weighting.
    yraw = ytr * ys + ym; md_rms = max(float(torch.sqrt(torch.mean(mises_crystal(yraw)[mtr] ** 2)).item()), 1e-6)

    def rot(v, q): return torch.einsum("bij,btj->bti", sm[q], v)
    def augment(x, y):
        b, t, _ = x.shape; q = torch.randint(0, 24, (b,), generator=gen, device=device); q[: b // 2] = ident
        xx = rot(x, q)  # normalized cubic tensor inputs are rotation-equivariant around train mean only approximately; use raw input rescaling below
        # Correct cubic augmentation in raw feature space using train-only scales.
        xm_t = torch.tensor(norm["input_mean"], dtype=torch.float32, device=device); xs_t = torch.tensor(norm["input_scale"], dtype=torch.float32, device=device)
        raw = x * xs_t + xm_t
        # For normalized scores, rotating normalized deviations is equivalent to rotating raw tensors and dividing by the same scales for stress/engineering tensors.
        xx = rot(x, q)
        sv = x[..., 18:30].gather(2, sp[q].view(b, 1, 12).expand(b, t, 12)) * sgn[q].view(b, 1, 12)
        xx = torch.cat([xx[..., :18], sv], dim=-1)
        yy = rot(y, q)
        return xx, yy

    def metrics(model, x, y, mask, detail=False):
        model.eval()
        with torch.no_grad():
            pred = model(x) * ys + ym; true = y * ys + ym; diff = pred - true
            e = diff[mask]; me = mises_crystal(pred)[mask] - mises_crystal(true)[mask]
            out = {"component_RMSE_MPa": float(torch.sqrt(torch.mean(e * e)).item()), "component_MAE_MPa": float(torch.mean(torch.abs(e)).item()), "mises_of_error_RMSE_MPa": float(torch.sqrt(torch.mean(me * me)).item()), "max_abs_component_error_MPa": float(torch.max(torch.abs(e)).item()), "all_finite": bool(torch.isfinite(pred[mask]).all().item())}
            if detail:
                paths = {}
                for meta in (train_meta if x is xtr else val_meta):
                    sl = slice(meta["start"], meta["end"]); mm = mask[sl]; ee = diff[sl][mm]; key = f"{meta['rve_id']}__{meta['path_key']}"
                    paths[key] = {"component_RMSE_MPa": float(torch.sqrt(torch.mean(ee * ee)).item()), "component_MAE_MPa": float(torch.mean(torch.abs(ee)).item()), "mises_of_error_RMSE_MPa": float(torch.sqrt(torch.mean((mises_crystal(pred[sl])[mm] - mises_crystal(true[sl])[mm]) ** 2)).item())}
                out["per_trajectory"] = paths
            return out

    model = CompactGRU(32).to(device); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=4)
    best = float("inf"); best_epoch = 0; best_state = copy.deepcopy(model.state_dict()); best_metrics = {}; bad = 0; history = []; started = time.time(); n = len(xtr)
    for epoch in range(1, epochs + 1):
        model.train(); order = torch.randperm(n, generator=gen, device=device); total = 0.0; batches = 0
        for st in range(0, n, batch):
            ix = order[st:st + batch]; xb, yb = xtr[ix], ytr[ix]; mb = mtr[ix]; pred = model(xb); w = mb.unsqueeze(-1).float()
            mse = (((pred - yb) ** 2) * w).sum() / (w.sum() * 6)
            mr = (((mises_crystal(pred * ys + ym) - mises_crystal(yb * ys + ym)) ** 2) * mb.float()).sum() / mb.float().sum() / (md_rms * md_rms)
            loss = mse + .15 * mr; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); total += float(loss.item()); batches += 1
        mm = metrics(model, xv, yv, mv); sched.step(mm["component_RMSE_MPa"]); row = {"epoch": epoch, "train_loss": total / batches, "validation_component_RMSE_MPa": mm["component_RMSE_MPa"], "validation_mises_error_RMSE_MPa": mm["mises_of_error_RMSE_MPa"], "learning_rate": float(opt.param_groups[0]["lr"]), "elapsed_s": time.time() - started}; history.append(row); print("W13_MULTIPATH_EPOCH", seed, json.dumps(row), flush=True)
        if mm["component_RMSE_MPa"] < best - 1e-7: best, best_epoch, best_metrics, bad = mm["component_RMSE_MPa"], epoch, mm, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: bad += 1
        if bad >= patience: break
    model.load_state_dict(best_state); final_val = metrics(model, xv, yv, mv, detail=True); train_detail = metrics(model, xtr, ytr, mtr, detail=True)
    outdir = W12 / "training"; outdir.mkdir(parents=True, exist_ok=True); md = ROOT / "models/polycrystal_w12" / f"compact_gru32_multipath_seed{seed}"; md.mkdir(parents=True, exist_ok=True); mp = md / "student.pt"
    torch.save({"state_dict": model.state_dict(), "kind": "polycrystal_w12_multipath_compact_gru32", "hidden": 32, "seed": seed, "best_epoch": best_epoch, "normalizer": str(norm_path.relative_to(ROOT)).replace("\\", "/"), "normalizer_sha256": sha(norm_path), "train_rve_ids": ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"], "validation_rve_id": "PC-RVE-TRAIN-A-003", "path_keys": ["tension", "compression", "shear", "nonprop"], "sequence_stride": STRIDE}, mp)
    pd.DataFrame(history).to_csv(outdir / f"seed{seed}_history.csv", index=False, lineterminator="\n")
    result = {"schema_version": "polycrystal_w13_multipath_student_v1", "seed": seed, "hidden": 32, "parameters": sum(p.numel() for p in model.parameters()), "model": str(mp.relative_to(ROOT)).replace("\\", "/"), "model_sha256": sha(mp), "best_epoch": best_epoch, "epochs_run": len(history), "elapsed_s": time.time() - started, "device": str(device), "sequence_stride": STRIDE, "augmentation": "none", "train_sequences": int(len(xtr)), "validation_sequences": int(len(xv)), "train_states_used": int(mtr.sum().item()), "validation_states_used": int(mv.sum().item()), "normalizer_sha256": sha(norm_path), "validation_early_stop": final_val, "train_used": train_detail, "validation_by_trajectory": final_val["per_trajectory"], "scope": "Train-only multipath normalized compact GRU32; validation PC-RVE-TRAIN-A-003 only. No calibration/final used."}
    (outdir / f"seed{seed}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"); return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, action="append"); ap.add_argument("--epochs", type=int, default=70); ap.add_argument("--patience", type=int, default=12); args = ap.parse_args()
    for seed in (args.seed or SEEDS):
        r = train(seed, args.epochs, args.patience); print("W13_MULTIPATH_DONE", json.dumps({"seed": seed, "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"], "validation": r["validation_early_stop"]}), flush=True)
