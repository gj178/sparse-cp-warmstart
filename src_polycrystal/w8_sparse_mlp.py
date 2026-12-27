"""Compact pointwise MLP baseline on the same polycrystal train-only ABI.

This is a deliberately sparse comparator to the recurrent model: one hidden
tanh layer, no hidden state, and no cubic augmentation.  It predicts the
accepted crystal-frame stress increment directly from the same 30 live
features.  Early stopping uses the isolated validation RVE; calibration and
final RVEs are not loaded.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .w8_poly_train import DATA, ROOT, W8, active, load_role, mises_crystal, sha


class SparseMLP(nn.Module):
    def __init__(self, hidden: int = 24) -> None:
        super().__init__()
        self.hidden = hidden
        self.fc1 = nn.Linear(30, hidden)
        self.fc2 = nn.Linear(hidden, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def train_sparse(hidden: int = 24, epochs: int = 220, patience: int = 35, batch: int = 8192, seed: int = 20261226) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm_path = DATA / "normalizer_d03_train_only_v1.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    xtr, ytr, train_ids = load_role("train", norm, device)
    xv, yv, val_ids = load_role("validation", norm, device)
    # A pointwise model sees states, so flatten complete sequences.
    xtr = xtr.reshape(-1, 30)
    ytr = ytr.reshape(-1, 6)
    xv = xv.reshape(-1, 30)
    yv = yv.reshape(-1, 6)
    ym = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device)
    ys = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)
    md_rms = max(float(torch.sqrt(torch.mean(mises_crystal(ytr * ys + ym) ** 2)).item()), 1e-6)
    model = SparseMLP(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17001)

    def validation_metrics() -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            pred = model(xv) * ys + ym
            true = yv * ys + ym
            diff = pred - true
            me = mises_crystal(pred) - mises_crystal(true)
            return {
                "component_RMSE_MPa": float(torch.sqrt(torch.mean(diff * diff)).item()),
                "component_MAE_MPa": float(torch.mean(torch.abs(diff)).item()),
                "mises_of_error_RMSE_MPa": float(torch.sqrt(torch.mean(me * me)).item()),
                "max_abs_component_error_MPa": float(torch.max(torch.abs(diff)).item()),
                "all_finite": bool(torch.isfinite(pred).all().item()),
            }

    best = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics: dict[str, float] = {}
    bad = 0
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
            pred = model(xtr[ix])
            yb = ytr[ix]
            mse = torch.mean((pred - yb) ** 2)
            mres = torch.mean((mises_crystal(pred * ys + ym) - mises_crystal(yb * ys + ym)) ** 2) / (md_rms * md_rms)
            loss = mse + 0.15 * mres
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach().item())
            batches += 1
        mm = validation_metrics()
        sched.step(mm["component_RMSE_MPa"])
        row = {"epoch": epoch, "train_loss": total / batches, "validation_component_RMSE_MPa": mm["component_RMSE_MPa"], "validation_mises_error_RMSE_MPa": mm["mises_of_error_RMSE_MPa"], "learning_rate": float(opt.param_groups[0]["lr"]), "elapsed_s": time.time() - started}
        history.append(row)
        print("W8_MLP_EPOCH", json.dumps(row), flush=True)
        if mm["component_RMSE_MPa"] < best - 1e-7:
            best, best_epoch, best_metrics, bad = mm["component_RMSE_MPa"], epoch, mm, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    final_metrics = validation_metrics()
    out = W8 / "training"
    out.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "models/polycrystal_w8" / f"sparse_mlp{hidden}_seed{seed}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "kind": "polycrystal_sparse_mlp_direct_increment_v1", "hidden": hidden,
        "seed": seed, "best_epoch": best_epoch, "normalizer": str(norm_path.relative_to(ROOT)).replace("\\", "/"),
        "normalizer_sha256": sha(norm_path), "train_rve_ids": train_ids, "validation_rve_ids": val_ids,
        "pointwise_no_hidden_state": True, "target_abi": "crystal-frame accepted stress increment MPa",
    }, model_path)
    pd.DataFrame(history).to_csv(out / f"sparse_mlp{hidden}_seed{seed}_history.csv", index=False, lineterminator="\n")
    result = {
        "schema_version": "polycrystal_w8_sparse_mlp_v1", "status": "trained_early_stopped_validation_only", "seed": seed, "hidden": hidden,
        "parameters": sum(p.numel() for p in model.parameters()), "model": str(model_path.relative_to(ROOT)).replace("\\", "/"), "model_sha256": sha(model_path),
        "best_epoch": best_epoch, "epochs_run": len(history), "elapsed_s": time.time() - started, "device": str(device),
        "train_point_states": int(len(xtr)), "validation_point_states": int(len(xv)), "train_rve_ids": train_ids, "validation_rve_ids": val_ids,
        "best_validation_during_training": best_metrics, "best_and_final_validation": final_metrics,
        "interpretation": "Compact pointwise direct-increment comparator, same features and train-only normalization as poly GRUs. It has no recurrent state and therefore cannot reconstruct history not present in current features.",
    }
    (out / f"sparse_mlp{hidden}_seed{seed}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    result = train_sparse()
    print("W8_MLP_DONE", json.dumps({"best_epoch": result["best_epoch"], "validation": result["best_and_final_validation"], "elapsed_s": result["elapsed_s"]}))
