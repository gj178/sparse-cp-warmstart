"""W14 optimization: path-balanced distillation of inherited strengths.

Hypothesis from W13: shared-scale hard-target MSE is dominated by large
nonproportional jumps, degrading tension/compression/shear where inherited
single-cell ensembles remain strong.  Teachers are used only on those three
paths; nonproportional supervision remains the accepted truth.  Validation-only
selection uses equal path weight and never opens calibration/final data.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

from .w8_poly_train import ResidualGRU
from .w9_student import CompactGRU
from .w13_multipath_train import load_role, sha
from .w12_normalize import OUT, ROOT, W12

SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
W14 = ROOT / "results/polycrystal_w14"
OLD_TEACHERS = [ROOT / f"models/online_consistent_v3/cubic_seed{seed}/gru64.pt" for seed in SEEDS]


def teacher_soft_train(x_new: torch.Tensor, hard_norm: torch.Tensor, meta: list[dict[str, Any]], device: torch.device, norm_new: dict, norm_old: dict) -> torch.Tensor:
    """Return teacher soft target in new-normalized units for ordinary paths; hard for nonprop."""
    n, tmax, _ = x_new.shape
    soft = hard_norm.clone()
    # Convert normalized student input back to raw features, then to old ABI.
    xm_new = torch.tensor(norm_new["input_mean"], dtype=torch.float32, device=device); xs_new = torch.tensor(norm_new["input_scale"], dtype=torch.float32, device=device)
    xm_old = torch.tensor(norm_old["input_mean"], dtype=torch.float32, device=device); xs_old = torch.tensor(norm_old["input_scale"], dtype=torch.float32, device=device)
    ym_old = torch.tensor(norm_old["target_mean"], dtype=torch.float32, device=device); ys_old = torch.tensor(norm_old["target_scale"], dtype=torch.float32, device=device)
    ym_new = torch.tensor(norm_new["target_mean"], dtype=torch.float32, device=device); ys_new = torch.tensor(norm_new["target_scale"], dtype=torch.float32, device=device)
    raw = x_new * xs_new + xm_new
    oldx = (raw - xm_old) / xs_old
    ordinary_rows = []
    for m in meta:
        if m["path_key"] != "nonprop":
            ordinary_rows.extend(range(m["start"], m["end"]))
    ix = torch.tensor(ordinary_rows, dtype=torch.long, device=device)
    accum = torch.zeros((len(ix), tmax, 6), dtype=torch.float32, device=device)
    with torch.no_grad():
        for path in OLD_TEACHERS:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            teacher = ResidualGRU(); teacher.load_state_dict(obj["state_dict"]); teacher.to(device).eval()
            for st in range(0, len(ix), 256):
                ii = ix[st:st + 256]
                o = teacher(oldx[ii])
                accum[st:st + len(ii)] += o
            del teacher
    accum /= float(len(OLD_TEACHERS))
    soft_raw = accum * ys_old + ym_old
    soft[ix] = (soft_raw - ym_new) / ys_new
    return soft


def persistence_by_path(meta: list[dict[str, Any]], y_norm: torch.Tensor, mask: torch.Tensor, norm: dict, device: torch.device) -> dict[str, float]:
    ym = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device); ys = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)
    raw = y_norm * ys + ym
    ans = {}
    for m in meta:
        sl = slice(m["start"], m["end"]); w = mask[sl]
        v = raw[sl][w]
        ans[m["path_key"]] = float(torch.sqrt(torch.mean(v * v)).item())
    return ans


def train(seed: int, epochs: int = 80, patience: int = 15, batch: int = 128) -> dict[str, Any]:
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = json.loads((OUT / "normalizer_multipath_train_only_v1.json").read_text()); oldnorm = json.loads((ROOT / "data_processed/online_v3/normalizer_v3.json").read_text())
    xtr, ytr, mtr, train_meta = load_role("train", norm, device); xv, yv, mv, val_meta = load_role("validation", norm, device)
    started_teacher = time.time(); soft = teacher_soft_train(xtr, ytr, train_meta, device, norm, oldnorm); teacher_s = time.time() - started_teacher
    # Per-trajectory inverse target-energy weight makes each path's normalized
    # regression contribute comparably rather than letting nonprop dominate.
    w = torch.ones(len(xtr), dtype=torch.float32, device=device)
    path_energy = {}
    for m in train_meta:
        sl = slice(m["start"], m["end"]); denom = float(torch.mean((ytr[sl][mtr[sl]]) ** 2).item()); energy = max(denom, 1e-8); w[sl] = 1.0 / energy; path_energy[m["path_key"]] = energy
    w = w / w.mean(); w = w.clamp(max=100.0)
    # Persistence baseline per validation path for an equal-path selection score.
    pers = persistence_by_path(val_meta, yv, mv, norm, device)
    ym_g = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device); ys_g = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)

    def eval_model(model):
        model.eval(); vals = {}
        with torch.no_grad():
            pred = model(xv) * ys_g + ym_g; true = yv * ys_g + ym_g; diff = pred - true
            for m in val_meta:
                sl = slice(m["start"], m["end"]); mm = mv[sl]; e = diff[sl][mm]
                vals[m["path_key"]] = {"component_RMSE_MPa": float(torch.sqrt(torch.mean(e * e)).item()), "component_MAE_MPa": float(torch.mean(torch.abs(e)).item()), "max_abs_component_MPa": float(torch.max(torch.abs(e)).item())}
        score = sum(vals[p]["component_RMSE_MPa"] / pers[p] for p in vals) / len(vals)
        return score, vals

    model = CompactGRU(32).to(device); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=4)
    best = float("inf"); best_epoch = 0; best_state = copy.deepcopy(model.state_dict()); best_score = None; best_paths = None; bad = 0; hist = []; t0 = time.time(); n = len(xtr); gen = torch.Generator(device=device); gen.manual_seed(seed + 71001)
    for epoch in range(1, epochs + 1):
        model.train(); order = torch.randperm(n, generator=gen, device=device); total = 0.0; batches = 0
        for st in range(0, n, batch):
            ix = order[st:st + batch]; pred = model(xtr[ix]); mb = mtr[ix].unsqueeze(-1).float(); wb = w[ix].view(-1, 1, 1)
            # Soft teacher path-balanced MSE plus a small hard truth anchor.
            wt = wb * mb
            loss_soft = (((pred - soft[ix]) ** 2) * wt).sum() / (wt.sum() * 6)
            loss_hard = (((pred - ytr[ix]) ** 2) * wt).sum() / (wt.sum() * 6)
            loss = loss_soft + .2 * loss_hard
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); total += float(loss.item()); batches += 1
        score, paths = eval_model(model); sched.step(score); row = {"epoch": epoch, "train_loss": total / batches, "validation_equal_path_score": score, "per_path": paths, "elapsed_s": time.time() - t0}; hist.append(row); print("W14_DISTILL_EPOCH", seed, json.dumps({"epoch": epoch, "loss": row["train_loss"], "score": score, "paths": {k: round(v["component_RMSE_MPa"], 4) for k, v in paths.items()}, "elapsed_s": row["elapsed_s"]}), flush=True)
        if score < best - 1e-6: best, best_epoch, best_score, best_paths, bad = score, epoch, score, paths, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: bad += 1
        if bad >= patience: break
    model.load_state_dict(best_state); score, paths = eval_model(model)
    # Full metrics helper writes max error etc already in paths; add overall from W13 helper.
    with torch.no_grad():
        pred_raw = model(xv) * ys_g + ym_g; diff = pred_raw - (yv * ys_g + ym_g); e = diff[mv]
        overall = {"component_RMSE_MPa": float(torch.sqrt(torch.mean(e * e)).item()), "component_MAE_MPa": float(torch.mean(torch.abs(e)).item()), "max_abs_component_MPa": float(torch.max(torch.abs(e)).item()), "all_finite": bool(torch.isfinite(pred_raw[mv]).all().item())}
    out = W14 / "training"; out.mkdir(parents=True, exist_ok=True); md = ROOT / "models/polycrystal_w14" / f"distill_gru32_seed{seed}"; md.mkdir(parents=True, exist_ok=True); mp = md / "student.pt"
    torch.save({"state_dict": model.state_dict(), "kind": "polycrystal_w14_path_balanced_distill_gru32", "hidden": 32, "seed": seed, "best_epoch": best_epoch, "normalizer": str((OUT / "normalizer_multipath_train_only_v1.json").relative_to(ROOT)).replace("\\", "/"), "normalizer_sha256": sha(OUT / "normalizer_multipath_train_only_v1.json"), "teachers": [str(p.relative_to(ROOT)).replace("\\", "/") for p in OLD_TEACHERS], "teacher_paths": ["tension", "compression", "shear"], "nonprop_target": "accepted hard truth", "path_energy": path_energy}, mp)
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_path"} for r in hist]).to_csv(out / f"seed{seed}_history.csv", index=False, lineterminator="\n")
    result = {"schema_version": "polycrystal_w14_distill_student_v1", "seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "model": str(mp.relative_to(ROOT)).replace("\\", "/"), "model_sha256": sha(mp), "best_epoch": best_epoch, "epochs_run": len(hist), "elapsed_s": time.time() - t0, "teacher_generation_s": teacher_s, "validation_equal_path_score": score, "validation_paths": paths, "validation_overall": overall, "persistence_paths": pers, "path_energy": path_energy, "recipe": "new train-only multipath normalization; inherited single-cell five-teacher soft targets only for tension/compression/shear; accepted hard targets for nonprop; inverse trajectory target-energy loss weights; no augmentation; validation equal-path relative RMSE early stop"}
    (out / f"seed{seed}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"); return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, action="append"); ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--patience", type=int, default=15); args = ap.parse_args()
    for seed in (args.seed or SEEDS):
        r = train(seed, args.epochs, args.patience); print("W14_DISTILL_DONE", json.dumps({"seed": seed, "best_epoch": r["best_epoch"], "score": r["validation_equal_path_score"], "paths": {k: v["component_RMSE_MPa"] for k, v in r["validation_paths"].items()}}), flush=True)
