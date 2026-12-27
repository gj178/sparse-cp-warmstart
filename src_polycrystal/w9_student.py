"""Train compact polycrystal GRU students distilled from the five W8 teachers.

Only the frozen D03 train RVEs provide teacher inputs/targets.  The separate
validation RVE selects the compact architecture/epoch; calibration and both
final RVEs are never opened here.
"""

from __future__ import annotations

import argparse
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

from .w8_poly_train import DATA, ROOT, SEEDS, W8, ResidualGRU, active, build_tables, load_role, mises_crystal, sha

W9 = ROOT / "results/polycrystal_w9"


class CompactGRU(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(30, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 6)

    def forward(self, x):
        return self.head(self.gru(x)[0])


def teacher_soft(x: torch.Tensor, norm: dict[str, Any], device: torch.device) -> torch.Tensor:
    outs = []
    for seed in SEEDS:
        obj = torch.load(ROOT / "models/polycrystal_w8" / f"gru_poly_seed{seed}" / "gru64.pt", map_location="cpu", weights_only=False)
        model = ResidualGRU(); model.load_state_dict(obj["state_dict"]); model.to(device).eval()
        pieces = []
        with torch.no_grad():
            for start in range(0, len(x), 512):
                pieces.append(model(x[start:start + 512].to(device)))
        outs.append(torch.cat(pieces))
        del model
    return torch.stack(outs).mean(0)


def train(hidden: int, seed: int = 20261224, epochs: int = 110, patience: int = 18, batch: int = 128) -> dict[str, Any]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = json.loads((DATA / "normalizer_d03_train_only_v1.json").read_text(encoding="utf-8"))
    xtr, ytr, train_ids = load_role("train", norm, device)
    xv, yv, val_ids = load_role("validation", norm, device)
    # Cache soft teacher targets in normalized target space.  They are fixed
    # functions of train-only inputs and frozen W8 checkpoints.
    soft = teacher_soft(xtr, norm, device)
    if soft.shape != ytr.shape or not torch.isfinite(soft).all():
        raise AssertionError("teacher targets")
    xm = torch.tensor(norm["input_mean"], dtype=torch.float32, device=device)
    xs = torch.tensor(norm["input_scale"], dtype=torch.float32, device=device)
    ym = torch.tensor(norm["target_mean"], dtype=torch.float32, device=device)
    ys = torch.tensor(norm["target_scale"], dtype=torch.float32, device=device)
    sm_np, sp_np, sgn_np, _, qs_np = build_tables()
    sm = torch.tensor(sm_np, device=device); sp = torch.tensor(sp_np, dtype=torch.long, device=device); sgn = torch.tensor(sgn_np, device=device)
    ident = next(i for i, q in enumerate(qs_np) if np.allclose(q, np.eye(3)))
    gen = torch.Generator(device=device); gen.manual_seed(seed + 31001)

    def rotate_tensor(v, q):
        return torch.einsum("bij,btj->bti", sm[q], v)

    def rotate_eng(v, q):
        t = torch.cat([v[..., :3], v[..., 3:] / 2], dim=-1); r = rotate_tensor(t, q)
        return torch.cat([r[..., :3], r[..., 3:] * 2], dim=-1)

    def augment(x, hard, teacher):
        b, t, _ = x.shape
        q = torch.randint(0, 24, (b,), generator=gen, device=device); q[: b // 2] = ident
        raw = x * xs + xm
        ps = rotate_tensor(raw[..., :6], q); cur = rotate_eng(raw[..., 6:12], q); dd = rotate_eng(raw[..., 12:18], q)
        perm = sp[q].view(b, 1, 12).expand(b, t, 12); sv = raw[..., 18:30].gather(2, perm) * sgn[q].view(b, 1, 12)
        xx = torch.cat([(ps - xm[:6]) / xs[:6], (cur - xm[6:12]) / xs[6:12], (dd - xm[12:18]) / xs[12:18], (sv - xm[18:30]) / xs[18:30]], dim=-1)
        yh = (rotate_tensor(hard * ys + ym, q) - ym) / ys
        yt = (rotate_tensor(teacher * ys + ym, q) - ym) / ys
        return xx, yh, yt

    def metrics(model):
        model.eval()
        with torch.no_grad():
            p = model(xv) * ys + ym; true = yv * ys + ym; diff = p - true
            me = mises_crystal(p) - mises_crystal(true)
            return {
                "component_RMSE_MPa": float(torch.sqrt(torch.mean(diff * diff)).item()),
                "component_MAE_MPa": float(torch.mean(torch.abs(diff)).item()),
                "mises_of_error_RMSE_MPa": float(torch.sqrt(torch.mean(me * me)).item()),
                "max_abs_component_error_MPa": float(torch.max(torch.abs(diff)).item()),
                "all_finite": bool(torch.isfinite(p).all().item()),
            }

    model = CompactGRU(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    best = float("inf"); best_epoch = 0; best_metrics = {}; best_state = copy.deepcopy(model.state_dict()); bad = 0
    history = []; started = time.time(); n = len(xtr)
    md_rms = max(float(torch.sqrt(torch.mean(mises_crystal(ytr * ys + ym) ** 2)).item()), 1e-6)
    for epoch in range(1, epochs + 1):
        model.train(); order = torch.randperm(n, generator=gen, device=device); total = 0.0; batches = 0
        for start in range(0, n, batch):
            ix = order[start:start + batch]
            xb, yh, yt = augment(xtr[ix], ytr[ix], soft[ix])
            pred = model(xb)
            loss_soft = torch.mean((pred - yt) ** 2)
            loss_hard = torch.mean((pred - yh) ** 2)
            # Distillation carries the five-teacher mean; a small hard-target
            # term keeps the physical accepted increment anchored.
            mres = torch.mean((mises_crystal(pred * ys + ym) - mises_crystal(yt * ys + ym)) ** 2) / (md_rms * md_rms)
            loss = 0.8 * loss_soft + 0.2 * loss_hard + 0.10 * mres
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += float(loss.item()); batches += 1
        mm = metrics(model); sched.step(mm["component_RMSE_MPa"])
        row = {"epoch": epoch, "train_loss": total / batches, "validation_component_RMSE_MPa": mm["component_RMSE_MPa"], "validation_mises_error_RMSE_MPa": mm["mises_of_error_RMSE_MPa"], "learning_rate": float(opt.param_groups[0]["lr"]), "elapsed_s": time.time() - started}
        history.append(row); print("W9_STUDENT_EPOCH", hidden, json.dumps(row), flush=True)
        if mm["component_RMSE_MPa"] < best - 1e-7:
            best, best_epoch, best_metrics, bad = mm["component_RMSE_MPa"], epoch, mm, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    out = W9 / "students"; out.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / "models/polycrystal_w9" / f"compact_gru{hidden}_seed{seed}"; model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "student.pt"
    torch.save({
        "state_dict": model.state_dict(), "kind": "polycrystal_w9_distilled_compact_gru", "hidden": hidden, "seed": seed, "best_epoch": best_epoch,
        "normalizer": str((DATA / "normalizer_d03_train_only_v1.json").relative_to(ROOT)).replace("\\", "/"), "normalizer_sha256": sha(DATA / "normalizer_d03_train_only_v1.json"),
        "train_rve_ids": train_ids, "validation_rve_ids": val_ids, "teacher_seeds": list(SEEDS), "target_abi": "crystal stress increment MPa",
    }, path)
    pd.DataFrame(history).to_csv(out / f"compact_gru{hidden}_seed{seed}_history.csv", index=False, lineterminator="\n")
    result = {
        "schema_version": "polycrystal_w9_compact_student_v1", "hidden": hidden, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
        "model": str(path.relative_to(ROOT)).replace("\\", "/"), "model_sha256": sha(path), "best_epoch": best_epoch, "epochs_run": len(history), "elapsed_s": time.time() - started,
        "train_rve_ids": train_ids, "validation_rve_ids": val_ids, "validation": best_metrics, "teacher": "mean normalized output of five frozen poly GRU64 teachers on train-only inputs",
        "loss": "0.8 soft teacher MSE + 0.2 hard target MSE + 0.10 normalized Mises mismatch",
    }
    (out / f"compact_gru{hidden}_seed{seed}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hidden", type=int, action="append"); ap.add_argument("--epochs", type=int, default=110); ap.add_argument("--patience", type=int, default=18)
    args = ap.parse_args()
    for h in (args.hidden or [16, 32]):
        r = train(h, epochs=args.epochs, patience=args.patience); print("W9_STUDENT_DONE", json.dumps(r), flush=True)
