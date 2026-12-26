"""Test learned cubic symmetry and construct a strictly equivariant average.

The corrected data augmentation transforms signed slip variables exactly,
but an ordinary GRU is not equivariant by construction.  This audit measures
its symmetry error on validation states and evaluates Reynolds/group
average over all 24 proper cubic rotations for seed 20261224.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "online_consistent_v3"
spec = importlib.util.spec_from_file_location("csym", ROOT / "src_model" / "train_corrected_symmetry_v2.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
device = c.device
stats_names = ["mps", "sps", "mle", "sle", "mdle", "sdle", "msd", "ssd", "mds", "sds"]
attrs = ["m_ps", "s_ps", "m_le", "s_le", "m_dle", "s_dle", "m_sd", "s_sd", "m_ds", "s_ds"]
S = {k: torch.tensor(getattr(c, a), dtype=torch.float32, device=device) for k, a in zip(stats_names, attrs)}


def rot(v, q):
    return torch.einsum("ij,btj->bti", c.SM[q], v)


def rot_eng(v, q):
    tensor = torch.cat([v[..., :3], v[..., 3:] / 2], dim=-1)
    rotated = rot(tensor, q)
    return torch.cat([rotated[..., :3], rotated[..., 3:] * 2], dim=-1)


def act_input(xn, q):
    # xn [B,T,30], q scalar GPU index.  Same representation used by trainer.
    B, T, _ = xn.shape
    pS = rot(xn[..., :6] * S["sps"] + S["mps"], q)
    cur = rot_eng(xn[..., 6:12] * S["sle"] + S["mle"], q)
    dd = rot_eng(xn[..., 12:18] * S["sdle"] + S["mdle"], q)
    raw_sdv = xn[..., 18:30] * S["ssd"] + S["msd"]
    perm = c.SP[q].view(1, 1, 12).expand(B, T, 12)
    signed_sdv = raw_sdv.gather(2, perm) * c.SGN[q].view(1, 1, 12)
    return torch.cat(
        [(pS - S["mps"]) / S["sps"], (cur - S["mle"]) / S["sle"],
         (dd - S["mdle"]) / S["sdle"], (signed_sdv - S["msd"]) / S["ssd"]], dim=-1
    )


def act_output(yn, q):
    raw = yn * S["sds"] + S["mds"]
    return (rot(raw, q) - S["mds"]) / S["sds"]


def inverse_index(q):
    qt = c.cubic_Q[q].T
    return next(i for i, r in enumerate(c.cubic_Q) if np.allclose(r, qt))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = c.ResidualGRU().to(device)
    obj = torch.load(ROOT / "models" / "corrected_symmetry_v2" / "seed_20261224" / "cubic_symmetry.pt",
                     map_location="cpu", weights_only=False)
    model.load_state_dict(obj["state_dict"]); model.eval()
    x = c.vX.to(device)
    mask = c.vMask.to(device)
    with torch.no_grad():
        y0 = model(x)
        avg = torch.zeros_like(y0)
        eq_sq = torch.zeros_like(y0)
        eq_count = 0
        for q in range(24):
            yq = model(act_input(x, q))
            back = act_output(yq, inverse_index(q))
            avg += back / 24.0
            # Learned symmetry residual: f(T_q x) versus T_q f(x).
            mapped_y0 = act_output(y0, q)
            eq_sq += (yq - mapped_y0) ** 2
            eq_count += 1
        eq_n = eq_sq.mean(dim=0) / eq_count
        count = mask.sum()
        m = mask.unsqueeze(-1)
        per_component_phys = torch.sqrt((eq_n * m).sum(dim=(0, 1)) / count) * S["sds"]
        report = {
            "model": "ordinary GRU seed20261224 trained with corrected augmentation",
            "validation_point_states": int(mask.sum().item()),
            "group_elements": 24,
            "equivariance_normalized_component_RMSE": float(torch.sqrt((eq_n * m).sum() / (count * 6)).item()),
            "equivariance_physical_component_RMSE_mean_MPa": float(per_component_phys.mean().item()),
            "equivariance_physical_component_RMSE_max_MPa": float(per_component_phys.max().item()),
            "note": "nonzero residual shows augmentation is soft, not architectural equivariance",
        }
        # Full validation metric for Reynolds-averaged seed24.
        raw_delta = (avg * S["sds"] + S["mds"]).cpu().numpy().astype(np.float32)
        L = c.vX.shape[1]
        pg = np.zeros((len(c.vx), L, 6), np.float32)
        n = len(c.vlens)
        for i in range(n):
            sg = c.valraw[i // 8]["S_global"][:, i % 8, :]
            prev = np.zeros((L, 6), np.float32)
            if c.vlens[i] > 1:
                prev[1:c.vlens[i]] = sg[:-1]
            pg[i] = prev + c.sample_increment(raw_delta[i], c.vrs[i])
            pg[i, 0] = 0
        report["group_averaged_seed24_validation"] = c.metrics(pg)
        np.save(OUT / "group_averaged_seed24_validation_predictions_global.npy", pg.astype(np.float32))
        # Small-batch check of strict equivariance of the averaged predictor.
        ids = torch.linspace(0, x.shape[0] * x.shape[1] - 1, 12, device=device).long()
        flat = x.reshape(-1, 30).index_select(0, ids).unsqueeze(1)
        def group_predict(z):
            out = torch.zeros((z.shape[0], 1, 6), device=device)
            for q in range(24):
                out += act_output(model(act_input(z, q)), inverse_index(q)) / 24.0
            return out
        f0 = group_predict(flat)
        errs = []
        for q in range(24):
            lhs = group_predict(act_input(flat, q))
            rhs = act_output(f0, q)
            errs.append(float(torch.sqrt(torch.mean((lhs - rhs) ** 2)).item()))
        report["group_averaged_strict_equivariance_check"] = {
            "states": 12, "rotations": 24,
            "normalized_RMSE_max": max(errs), "normalized_RMSE_mean": float(np.mean(errs)),
            "physical_scale_MPa": [float(v) for v in c.s_ds],
        }
    (OUT / "equivariance_audit_seed24.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
