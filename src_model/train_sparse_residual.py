"""Train a receipt-free MLP that predicts the stress residual over a classical guess.

Only states in the reversal event set are used.  The network consumes live
online-consistent features already captured from the UMAT and predicts a
six-component correction in the evolving crystal frame.  At inference time it
is evaluated only when the cheap event gate is open.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stress_matrix(v: np.ndarray) -> np.ndarray:
    m = np.zeros(v.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def rotate_stress(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    m = g @ stress_matrix(v) @ np.swapaxes(g, -1, -2)
    return np.stack(
        [m[..., 0, 0], m[..., 1, 1], m[..., 2, 2],
         m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]],
        axis=-1,
    )


def tensor_cosines(dst_crystal: np.ndarray) -> np.ndarray:
    """Cosine between successive engineering tensor strains, per integration point."""
    d = dst_crystal
    dot = (
        np.sum(d[1:, :, :3] * d[:-1, :, :3], axis=-1)
        + 0.5 * np.sum(d[1:, :, 3:] * d[:-1, :, 3:], axis=-1)
    )
    na = np.sum(d[1:, :, :3] ** 2, axis=-1) + 0.5 * np.sum(d[1:, :, 3:] ** 2, axis=-1)
    nb = np.sum(d[:-1, :, :3] ** 2, axis=-1) + 0.5 * np.sum(d[:-1, :, 3:] ** 2, axis=-1)
    cos = np.ones(d.shape[:2], dtype=np.float64)
    cos[1:] = dot / np.maximum(np.sqrt(na * nb), 1e-30)
    return np.clip(cos, -1.0, 1.0)


def base_multiplier(
    cos: np.ndarray, dst_norm: np.ndarray, rule: str,
    beta: float, power: float, step_scale: float,
) -> np.ndarray:
    if rule == "fixed":
        return np.full_like(cos, beta)
    if rule == "cos_power":
        return beta * np.maximum(cos, 0.0) ** power
    if rule == "step_size":
        return beta / (1.0 + dst_norm / max(step_scale, 1e-12))
    raise ValueError(rule)


def collect(
    split: str, beta: float, rule: str, power: float,
    step_scale: float, cos_max: float,
):
    processed = ROOT / "data_processed/online_v3" / split / "online_v3_sequences.h5"
    raw_name = "training_dataset_v1.h5" if split == "train" else f"{split}_dataset_v1.h5"
    raw = ROOT / "data_raw/formal_v1" / split / raw_name
    xs, ys, base_ys, ids = [], [], [], []
    with h5py.File(processed, "r") as fp, h5py.File(raw, "r") as fr:
        for pid in sorted(fp["trajectories"].keys()):
            grp = fp["trajectories"][pid]
            x = grp["input_raw"][()].astype(np.float32, copy=False)
            target = grp["target_raw"][()].astype(np.float64)
            g = grp["G"][()].astype(np.float64)
            truth = fr["trajectories"][pid]["stress_ip"][()].astype(np.float64)
            T, IP = x.shape[:2]
            cos = tensor_cosines(x[:, :, 12:18].astype(np.float64))
            dst = x[:, :, 12:18].astype(np.float64)
            dst_norm = np.sqrt(
                np.sum(dst[:, :, :3] ** 2, axis=-1)
                + 0.5 * np.sum(dst[:, :, 3:] ** 2, axis=-1)
            )
            slope = np.zeros((T, IP, 6), dtype=np.float64)
            # State t predicts truth[t+1].  Two committed histories are required
            # for a classical extrapolation, so t=0 and t=1 stay at persistence.
            slope[2:] = truth[2:T] - truth[1:T - 1]
            mult = base_multiplier(cos, dst_norm, rule, beta, power, step_scale)
            base = mult[..., None] * rotate_stress(slope, g)
            base[:2] = 0.0
            mask = cos <= cos_max
            mask[:2] = False
            y = target - base
            xs.append(x[mask])
            ys.append(y[mask].astype(np.float32))
            base_ys.append(base[mask].astype(np.float32))
            ids.extend([(pid, int(k), int(p)) for k, p in np.argwhere(mask)])
    return (
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(base_ys).astype(np.float32),
        ids,
    )


class ResidualMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.fc1 = nn.Linear(30, hidden)
        self.fc2 = nn.Linear(hidden, 6)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


def rms_mpa(vec: torch.Tensor) -> float:
    # Component RMSE on normalizer units converted outside this helper.
    return float(torch.sqrt(torch.mean(vec * vec)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--hidden", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--patience", type=int, default=70)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument(
        "--base-rule", choices=["fixed", "cos_power", "step_size"], default="fixed"
    )
    ap.add_argument("--cos-power", type=float, default=4.0)
    ap.add_argument("--step-scale", type=float, default=0.004)
    ap.add_argument("--event-cos-max", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    xtr, ytr, btr, idtr = collect(
        "train", args.beta, args.base_rule, args.cos_power,
        args.step_scale, args.event_cos_max
    )
    xva, yva, bva, idva = collect(
        "validation", args.beta, args.base_rule, args.cos_power,
        args.step_scale, args.event_cos_max
    )
    print("EVENTS", {"train": len(xtr), "validation": len(xva)}, flush=True)

    norm = json.loads(
        (ROOT / "data_processed/online_v3/normalizer_v3.json").read_text()
    )
    im = np.asarray(norm["input_mean"], dtype=np.float32)
    isc = np.asarray(norm["input_scale"], dtype=np.float32)
    xn_tr = torch.from_numpy((xtr - im) / isc)
    xn_va = torch.from_numpy((xva - im) / isc)
    ym = ytr.mean(axis=0, dtype=np.float64).astype(np.float32)
    ysd = np.maximum(ytr.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    yn_tr = torch.from_numpy((ytr - ym) / ysd)
    yn_va = torch.from_numpy((yva - ym) / ysd)
    yt = torch.from_numpy(ytr)
    yv = torch.from_numpy(yva)

    model = ResidualMLP(args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    gen = torch.Generator().manual_seed(args.seed)
    best = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(xn_tr), generator=gen)
        total = 0.0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            opt.zero_grad(set_to_none=True)
            pred = model(xn_tr[idx])
            loss = loss_fn(pred, yn_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item()) * len(idx)
        model.eval()
        with torch.no_grad():
            pv = model(xn_va)
            val_loss = float(loss_fn(pv, yn_va).item())
            pred = pv.numpy() * ysd + ym
            base_comp_rmse = float(np.sqrt(np.mean((yva) ** 2)))
            corrected_comp_rmse = float(np.sqrt(np.mean((yva - pred) ** 2)))
            base_vec = np.sqrt(np.sum(yva ** 2, axis=1))
            corr_vec = np.sqrt(np.sum((yva - pred) ** 2, axis=1))
        if epoch == 1 or epoch % 20 == 0 or val_loss < best:
            print(
                f"EPOCH {epoch:03d} val_loss={val_loss:.5f} "
                f"base_component_rmse={base_comp_rmse:.3f} "
                f"corrected_component_rmse={corrected_comp_rmse:.3f} MPa",
                flush=True,
            )
        history.append({
            "epoch": epoch, "train_loss": total / len(order), "val_loss": val_loss,
            "base_component_rmse_mpa": base_comp_rmse,
            "corrected_component_rmse_mpa": corrected_comp_rmse,
        })
        if val_loss < best - 1e-6:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = model(xn_va).numpy() * ysd + ym
    residual_error = yva - pv
    base_vec = np.sqrt(np.sum(yva ** 2, axis=1))
    corr_vec = np.sqrt(np.sum(residual_error ** 2, axis=1))
    metrics = {
        "train_events": int(len(xtr)),
        "validation_events": int(len(xva)),
        "base_component_rmse_mpa": float(np.sqrt(np.mean(yva ** 2))),
        "corrected_component_rmse_mpa": float(np.sqrt(np.mean(residual_error ** 2))),
        "component_rmse_reduction_percent": float(
            100 * (1 - np.sqrt(np.mean(residual_error ** 2)) / np.sqrt(np.mean(yva ** 2)))
        ),
        "base_vector_norm_rmse_mpa": float(np.sqrt(np.mean(base_vec ** 2))),
        "corrected_vector_norm_rmse_mpa": float(np.sqrt(np.mean(corr_vec ** 2))),
        "vector_norm_reduction_percent": float(
            100 * (1 - np.sqrt(np.mean(corr_vec ** 2)) / np.sqrt(np.mean(base_vec ** 2)))
        ),
        "base_vector_norm_median_mpa": float(np.median(base_vec)),
        "corrected_vector_norm_median_mpa": float(np.median(corr_vec)),
        "base_vector_norm_p99_mpa": float(np.quantile(base_vec, 0.99)),
        "corrected_vector_norm_p99_mpa": float(np.quantile(corr_vec, 0.99)),
        "corrected_worse_fraction": float(np.mean(corr_vec > base_vec)),
        "corrected_beneficial_fraction": float(np.mean(corr_vec < base_vec)),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best),
        "train_residual_norm_p99_mpa": float(np.quantile(np.linalg.norm(ytr, axis=1), 0.99)),
        "train_residual_norm_p999_mpa": float(np.quantile(np.linalg.norm(ytr, axis=1), 0.999)),
        "train_residual_norm_max_mpa": float(np.max(np.linalg.norm(ytr, axis=1))),
        "predicted_residual_norm_p99_mpa": float(np.quantile(np.linalg.norm(pv, axis=1), 0.99)),
        "predicted_residual_norm_max_mpa": float(np.max(np.linalg.norm(pv, axis=1))),
    }
    # Real vector-norm error is sqrt(sum component squared), not sqrt(mean * 6).
    # Store the unambiguous vector RMSE in the checkpoint and metrics.
    checkpoint = {
        "kind": "sparse_residual_mlp_v1",
        "state_dict": best_state,
        "hidden": args.hidden,
        "args": vars(args),
        "input_mean": im.tolist(),
        "input_scale": isc.tolist(),
        "residual_mean_mpa": ym.tolist(),
        "residual_scale_mpa": ysd.tolist(),
        "metrics": metrics,
    }
    model_path = out / "residual_mlp.pt"
    torch.save(checkpoint, model_path)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Fortran asset: W1(hidden,30), b1(hidden), W2(6,hidden), b2(6),
    # input mean/scale, residual mean/scale, and prediction norm cap.
    sd = model.state_dict()
    cap = 60.0
    arrays = [
        sd["fc1.weight"].numpy().astype("<f8").ravel(),
        sd["fc1.bias"].numpy().astype("<f8").ravel(),
        sd["fc2.weight"].numpy().astype("<f8").ravel(),
        sd["fc2.bias"].numpy().astype("<f8").ravel(),
        im.astype("<f8"), isc.astype("<f8"), ym.astype("<f8"), ysd.astype("<f8"),
        np.asarray([cap], dtype="<f8"),
    ]
    flat = np.concatenate(arrays)
    asset = out / "residual_mlp.bin"
    flat.tofile(asset)
    manifest = {
        "format": "sparse_residual_mlp_v1",
        "architecture": f"30-{args.hidden}-6 tanh",
        "float_count": int(flat.size),
        "prediction_norm_cap_mpa": cap,
        "model_sha256": sha256(model_path),
        "asset_sha256": sha256(asset),
        "metrics": metrics,
    }
    (out / "asset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
