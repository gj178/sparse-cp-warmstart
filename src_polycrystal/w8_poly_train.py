"""Train five polycrystal-specific residual GRU v3 seeds on the frozen D03 split.

Normalization statistics are fitted on the two train RVEs only.  The
validation RVE is used only for early stopping and learning-rate selection.
No calibration or final RVE is opened by this module.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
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

ROOT = Path(__file__).resolve().parents[1]
W8 = ROOT / "results/polycrystal_w8"
DATA = ROOT / "data_polycrystal_w8"
SEEDS = (20261224, 20261225, 20261226, 20261227, 20261228)


class ResidualGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(30, 64, batch_first=True)
        self.head = nn.Linear(64, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gru(x)[0])


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def active(role: str) -> list[dict[str, Any]]:
    split = json.loads((W8 / "d03_frozen_split.json").read_text(encoding="utf-8"))
    return [row for row in split["records"] if row["active_in_w8_pilot"] and row["d03_role"] == role]


def h5_path(row: dict[str, Any]) -> Path:
    return DATA / row["d03_role"] / f"{row['rve_id']}-UNIAXIAL-accepted-v1.h5"


def fit_normalizer() -> dict[str, Any]:
    rows = active("train")
    if len(rows) != 2:
        raise AssertionError("D03 frozen train role must contain exactly two active RVEs")
    s1 = np.zeros(30, np.float64)
    s2 = np.zeros(30, np.float64)
    t1 = np.zeros(6, np.float64)
    t2 = np.zeros(6, np.float64)
    count = 0
    provenance = []
    for row in rows:
        path = h5_path(row)
        with h5py.File(path, "r") as handle:
            traj = handle["trajectories"][row["rve_id"]]
            # Stream one accepted frame at a time.  This avoids materializing a
            # second 70-million-value float64 copy while accumulating sums.
            for t in range(traj["input_raw"].shape[0]):
                x = traj["input_raw"][t].reshape(-1, 30)
                y = traj["target_raw"][t].reshape(-1, 6)
                xf = x.astype(np.float64)
                yf = y.astype(np.float64)
                s1 += xf.sum(0)
                s2 += (xf * xf).sum(0)
                t1 += yf.sum(0)
                t2 += (yf * yf).sum(0)
                count += len(x)
        provenance.append({"rve_id": row["rve_id"], "path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(path)})
    mean = s1 / count
    scale = np.sqrt(np.maximum(s2 / count - mean * mean, 0.0))
    tmean = t1 / count
    tscale = np.sqrt(np.maximum(t2 / count - tmean * tmean, 0.0))
    if np.min(scale) <= 0 or np.min(tscale) <= 0:
        raise AssertionError("degenerate train-only normalizer")
    names = [f"prev_stress_{i}" for i in range(1, 7)] + [f"hencky_eng_{i}" for i in range(1, 7)] + [f"dstran_eng_{i}" for i in range(1, 7)] + [f"sdv_{i}" for i in range(1, 13)]
    norm = {
        "version": "polycrystal_w8_d03_train_only_v1",
        "fit_roles": ["train"],
        "fit_rve_ids": [row["rve_id"] for row in rows],
        "excluded_roles": ["development", "validation_for_early_stopping", "calibration", "final"],
        "rows": int(count),
        "population_ddof": 0,
        "input_mean": mean.tolist(), "input_scale": scale.tolist(),
        "target_mean": tmean.tolist(), "target_scale": tscale.tolist(),
        "feature_names": names,
        "provenance": provenance,
        "interpretation": "Train-only normalization for independent polycrystal RVE trajectories; unlike the inherited single-cell normalizer, means, variances and target scales are estimated from D03 train RVEs.",
    }
    path = DATA / "normalizer_d03_train_only_v1.json"
    path.write_text(json.dumps(norm, indent=2) + "\n", encoding="utf-8", newline="\n")
    return norm


def load_role(role: str, norm: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    xm = np.asarray(norm["input_mean"], np.float32)
    xs = np.asarray(norm["input_scale"], np.float32)
    ym = np.asarray(norm["target_mean"], np.float32)
    ys = np.asarray(norm["target_scale"], np.float32)
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ids = []
    for row in active(role):
        path = h5_path(row)
        with h5py.File(path, "r") as handle:
            traj = handle["trajectories"][row["rve_id"]]
            raw = traj["input_raw"][:]  # T,E,IP,30
            tar = traj["target_raw"][:]  # T,E,IP,6
        t, e, ip, _ = raw.shape
        # One sequence is the complete accepted history of one element/IP.
        xs_list.append(((raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30) - xm) / xs).astype(np.float32))
        ys_list.append(((tar.transpose(1, 2, 0, 3).reshape(e * ip, t, 6) - ym) / ys).astype(np.float32))
        ids.append(row["rve_id"])
    return torch.from_numpy(np.concatenate(xs_list)).to(device), torch.from_numpy(np.concatenate(ys_list)).to(device), ids


def build_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Same audited cubic slip-sector augmentation as online_consistent_v3."""
    d = np.array([[1, -1, 0], [0, 1, -1], [1, 0, -1], [1, 1, 0], [0, 1, -1], [1, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, -1], [1, -1, 0], [0, 1, 1], [1, 0, 1]], float)
    n = np.array([[1, 1, 1]] * 3 + [[-1, 1, 1]] * 3 + [[1, -1, 1]] * 3 + [[1, 1, -1]] * 3, float)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n /= np.linalg.norm(n, axis=1)[:, None]
    qs = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            q = np.zeros((3, 3))
            for j in range(3):
                q[perm[j], j] = signs[j]
            if np.linalg.det(q) > 0.5:
                qs.append(q)
    sm, perms, signs_all = [], [], []
    for q in qs:
        mat = np.zeros((6, 6))
        for j in range(6):
            vec = np.zeros(6)
            vec[j] = 1
            m = np.zeros((3, 3))
            m[0, 0], m[1, 1], m[2, 2] = vec[0], vec[1], vec[2]
            m[0, 1] = m[1, 0] = vec[3]
            m[0, 2] = m[2, 0] = vec[4]
            m[1, 2] = m[2, 1] = vec[5]
            r = q.T @ m @ q
            mat[:, j] = [r[0, 0], r[1, 1], r[2, 2], r[0, 1], r[0, 2], r[1, 2]]
        sm.append(mat)
        dp, np_ = d @ q, n @ q
        old_new = []
        for i in range(12):
            cand = []
            for j in range(12):
                dd, nn = dp[i] @ d[j], np_[i] @ n[j]
                if abs(abs(dd) - 1) < 1e-8 and abs(abs(nn) - 1) < 1e-8:
                    cand.append((j, int(np.sign(dd * nn))))
            if len(cand) != 1:
                raise AssertionError(cand)
            old_new.append(cand[0])
        perm = [j for j, _ in old_new]
        inv = np.argsort(perm)
        sg = [0] * 12
        for i, (j, sign) in enumerate(old_new):
            sg[j] = sign
        perms.append(inv.tolist())
        signs_all.append(sg)
    return np.asarray(sm, np.float32), np.asarray(perms), np.asarray(signs_all, np.float32), np.arange(len(qs)), np.asarray(qs)


def mises_crystal(v: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(0.5 * ((v[..., 0] - v[..., 1]) ** 2 + (v[..., 1] - v[..., 2]) ** 2 + (v[..., 2] - v[..., 0]) ** 2) + 3 * (v[..., 3] ** 2 + v[..., 4] ** 2 + v[..., 5] ** 2), min=1e-16))


def train(seed: int, epochs: int, patience: int, batch: int) -> dict[str, Any]:
    norm_path = DATA / "normalizer_d03_train_only_v1.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    if norm["fit_rve_ids"] != [row["rve_id"] for row in active("train")]:
        raise AssertionError("normalizer provenance does not match frozen train RVEs")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xtr, ytr, train_ids = load_role("train", norm, device)
    xv, yv, val_ids = load_role("validation", norm, device)
    xm = torch.tensor(norm["input_mean"], dtype=torch.float32, device=device)
    xs = torch.tensor(norm["input_scale"], dtype=torch.float32, device=device)
    ym = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device)
    ys = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)
    sm_np, sp_np, sgn_np, _, qs_np = build_tables()
    sm = torch.tensor(sm_np, device=device)
    sp = torch.tensor(sp_np, dtype=torch.long, device=device)
    sgn = torch.tensor(sgn_np, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 9001)
    ident = next(i for i, q in enumerate(qs_np) if np.allclose(q, np.eye(3)))

    def rotate_tensor(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,btj->bti", sm[q], v)

    def rotate_eng(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        t = torch.cat([v[..., :3], v[..., 3:] / 2], dim=-1)
        r = rotate_tensor(t, q)
        return torch.cat([r[..., :3], r[..., 3:] * 2], dim=-1)

    def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, _ = x.shape
        q = torch.randint(0, 24, (b,), generator=gen, device=device)
        q[: b // 2] = ident
        raw = x * xs + xm
        ps = rotate_tensor(raw[..., :6], q)
        cur = rotate_eng(raw[..., 6:12], q)
        dd = rotate_eng(raw[..., 12:18], q)
        perm = sp[q].view(b, 1, 12).expand(b, x.shape[1], 12)
        sv = raw[..., 18:30].gather(2, perm) * sgn[q].view(b, 1, 12)
        xx = torch.cat([(ps - xm[:6]) / xs[:6], (cur - xm[6:12]) / xs[6:12], (dd - xm[12:18]) / xs[12:18], (sv - xm[18:30]) / xs[18:30]], dim=-1)
        rawy = rotate_tensor(y * ys + ym, q)
        return xx, (rawy - ym) / ys

    train_raw_y = ytr * ys + ym
    md_rms = max(float(torch.sqrt(torch.mean(mises_crystal(train_raw_y) ** 2)).item()), 1e-6)

    def validation_metrics(model: nn.Module) -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            pred_norm = model(xv)
            pred = pred_norm * ys + ym
            true = yv * ys + ym
            diff = pred - true
            mises_error = mises_crystal(pred) - mises_crystal(true)
            return {
                "component_RMSE_MPa": float(torch.sqrt(torch.mean(diff * diff)).item()),
                "component_MAE_MPa": float(torch.mean(torch.abs(diff)).item()),
                "mises_of_error_RMSE_MPa": float(torch.sqrt(torch.mean(mises_error * mises_error)).item()),
                "max_abs_component_error_MPa": float(torch.max(torch.abs(diff)).item()),
                "all_finite": bool(torch.isfinite(pred).all().item()),
            }

    model = ResidualGRU().to(device)
    start_param = copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    best = float("inf")
    bad = 0
    best_epoch = 0
    best_state = copy.deepcopy(start_param)
    best_metrics: dict[str, float] = {}
    started = time.time()
    history = []
    n = len(xtr)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen, device=device)
        total = 0.0
        batches = 0
        for start in range(0, n, batch):
            ix = order[start:start + batch]
            xb, yb = augment(xtr[ix], ytr[ix])
            pred = model(xb)
            mse = torch.mean((pred - yb) ** 2)
            mres = torch.mean((mises_crystal(pred * ys + ym) - mises_crystal(yb * ys + ym)) ** 2) / (md_rms * md_rms)
            loss = mse + 0.15 * mres
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().item())
            batches += 1
        metrics = validation_metrics(model)
        sched.step(metrics["component_RMSE_MPa"])
        row = {"epoch": epoch, "train_loss": total / batches, "validation_component_RMSE_MPa": metrics["component_RMSE_MPa"], "validation_mises_error_RMSE_MPa": metrics["mises_of_error_RMSE_MPa"], "learning_rate": float(opt.param_groups[0]["lr"]), "elapsed_s": time.time() - started}
        history.append(row)
        print("W8_POLY_EPOCH", seed, json.dumps(row), flush=True)
        if metrics["component_RMSE_MPa"] < best - 1e-7:
            best = metrics["component_RMSE_MPa"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = metrics
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    final_val = validation_metrics(model)
    out = W8 / "training"
    out.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / "models/polycrystal_w8" / f"gru_poly_seed{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "gru64.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "kind": "polycrystal_online_consistent_v1",
        "architecture": "ResidualGRU(30->64->6) same state_dict keys as online_consistent_v3",
        "variant": "cubic", "seed": seed, "best_epoch": best_epoch,
        "normalizer": str(norm_path.relative_to(ROOT)).replace("\\", "/"),
        "normalizer_sha256": sha(norm_path),
        "train_rve_ids": train_ids, "validation_rve_ids": val_ids,
        "target_abi": "crystal-frame accepted stress increment MPa, evolving gmatinv_t frame",
    }, model_path)
    pd.DataFrame(history).to_csv(out / f"seed{seed}_history.csv", index=False, lineterminator="\n")
    result = {
        "schema_version": "polycrystal_w8_trained_seed_v1", "seed": seed, "model": str(model_path.relative_to(ROOT)).replace("\\", "/"), "model_sha256": sha(model_path),
        "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch, "epochs_run": len(history),
        "elapsed_s": time.time() - started, "device": str(device), "train_sequences": int(len(xtr)), "validation_sequences": int(len(xv)),
        "train_rve_ids": train_ids, "validation_rve_ids": val_ids, "normalizer_sha256": sha(norm_path),
        "best_and_final_validation": final_val, "best_validation_during_training": best_metrics,
        "variants": {"normalizer_fit": "poly train RVEs only", "early_stopping": "separate validation RVE only", "cubic_augmentation": "deterministic seeded, first half identity"},
        "interpretation": "Polycrystal-specific five-seed retraining experiment on one uniaxial family; validation is RVE-disjoint but not a final-test estimate.",
    }
    (out / f"seed{seed}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["normalize", "train", "all"])
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    if args.action in {"normalize", "all"}:
        n = fit_normalizer()
        print("W8_NORMALIZER", json.dumps({"rows": n["rows"], "fit_rve_ids": n["fit_rve_ids"], "max_input_scale": max(n["input_scale"])}), flush=True)
    if args.action in {"train", "all"}:
        for seed in (args.seed or list(SEEDS)):
            print("W8_TRAIN_START", seed, flush=True)
            result = train(seed, args.epochs, args.patience, args.batch)
            print("W8_TRAIN_DONE", json.dumps({"seed": seed, "best_epoch": result["best_epoch"], "validation": result["best_and_final_validation"], "elapsed_s": result["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
