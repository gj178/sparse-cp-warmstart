"""Relate corrected single-model online iteration changes to physical regimes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corrected_symmetry_v2" / "iteration_benefit_mechanism.json"
lab = pd.read_csv(ROOT / "results" / "corrected_symmetry_v2" / "corrected_single_online_labels.csv")
result = {}
for pid, g in lab.groupby("trajectory"):
    z = np.load(ROOT / "data_raw" / "formal_v1" / "validation" / "npz" / f"{pid}.npz")
    rows = g.sort_values(["kinc", "npt"])
    d = rows.delta_iters.to_numpy()
    pred = rows[[f"delta{i}" for i in range(1, 7)]].to_numpy()
    k = rows.kinc.to_numpy(); ip = rows.npt.to_numpy() - 1
    cos = np.zeros(len(d)); de_norm = np.zeros(len(d))
    for ipx in range(8):
        ix = np.where(ip == ipx)[0]
        le = z["log_strain_ip"][:, ipx, :3]
        de = np.diff(le, axis=0)
        cc = np.sum(de[1:] * de[:-1], axis=1) / (
            np.linalg.norm(de[1:], axis=1) * np.linalg.norm(de[:-1], axis=1) + 1e-30
        )
        cos[ix[0]] = 1.0; cos[ix[1:]] = cc
        de_norm[ix] = np.linalg.norm(de, axis=1)
    sdv = z["sdv_ip"]
    activity = np.array([np.max(np.abs(sdv[k[j], ip[j]] - sdv[k[j] - 1, ip[j]])) for j in range(len(d))])
    pnorm = np.linalg.norm(pred, axis=1)
    target_delta = z["stress_ip"][k, ip] - z["stress_ip"][k - 1, ip]
    derr = np.linalg.norm(pred - target_delta, axis=1)
    features = {"predicted_increment_norm": pnorm, "prediction_error_norm": derr,
                "strain_increment_norm": de_norm, "max_slip_sdv_increment": activity,
                "increment_direction_cosine": cos}
    rec = {"family": g.family.iloc[0], "states": len(d), "net_delta_iters": int(d.sum()),
           "spearman_with_delta_iters": {n: float(spearmanr(x, d).statistic) for n, x in features.items()},
           "regimes": {}}
    for name, m in [("direction_reversal_cos_lt_0.2", cos < 0.2), ("continued_cos_ge_0.2", cos >= 0.2)]:
        if m.any():
            rec["regimes"][name] = {
                "states": int(m.sum()), "net_delta_iters": int(d[m].sum()),
                "improved": int((d[m] < 0).sum()), "worsened": int((d[m] > 0).sum()),
                "mean_predicted_increment_norm_MPa": float(pnorm[m].mean()),
                "mean_prediction_error_norm_MPa": float(derr[m].mean()),
                "mean_slip_sdv_increment": float(activity[m].mean()),
            }
    result[pid] = rec
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
