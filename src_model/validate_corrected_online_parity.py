"""PyTorch-vs-Fortran parity for corrected signed-symmetry seed 20261224.

Uses the previously captured, non-invasive UMAT online features for FV1_0641
and compares against the corrected Fortran hybrid log.  No model is refit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import validate_fortran_online_predictor as v

ROOT = v.ROOT
csv = ROOT / "results" / "corrected_symmetry_v2" / "online_single_seed20261224_FV1_0641_hybrid.csv"

# v.build_reference computes the same normalized online inputs used by the
# captured interface.  Its old three-model output is not used below.
ref = v.build_reference()
x = ref["x"]  # [accepted increment, IP, 30]
k_count, n_ip = x.shape[:2]
model = v.GRU()
state = torch.load(ROOT / "models" / "corrected_symmetry_v2" / "seed_20261224" / "cubic_symmetry.pt",
                   map_location="cpu", weights_only=False)["state_dict"]
model.load_state_dict(state); model.eval()
xseq = np.concatenate([np.zeros((1, n_ip, 30), np.float32), x], axis=0)
inp = torch.from_numpy(xseq.transpose(1, 0, 2))
norm = json.loads((ROOT / "results" / "adjustment_v2_corrected" / "train_only_residual_normalizer.json").read_text())
m_ds = np.asarray(norm["delta_stress_mean"], np.float32); s_ds = np.asarray(norm["delta_stress_scale"], np.float32)
with torch.no_grad():
    pred = model(inp).numpy() * s_ds + m_ds  # normalized [IP, accepted+zero, 6]
pred_c = pred.transpose(1, 0, 2)
d = pd.read_csv(v.CAPTURE / "online_states.csv").sort_values(["kinc", "npt"])
g = np.zeros((k_count, n_ip, 3, 3))
for t in range(k_count):
    for ip in range(n_ip):
        row = d[(d.kinc == t + 1) & (d.npt == ip + 1)].iloc[0]
        g[t, ip] = np.array([[row[f"prev_gmat{a}{b}"] for b in (1, 2, 3)] for a in (1, 2, 3)])
expected = np.zeros((k_count, n_ip, 6))
for t in range(k_count):
    for ip in range(n_ip):
        expected[t, ip] = v.sample_stress_from_crystal(pred_c[t + 1, ip].astype(float), g[t, ip])
actual = pd.read_csv(csv).sort_values(["kinc", "npt"])
ad = actual[[f"delta{i}" for i in range(1, 7)]].to_numpy()
e = ad - expected.reshape(-1, 6)
report = {
    "model": "corrected_symmetry_v2 seed_20261224",
    "rows": len(actual), "delta_RMSE_MPa": float(np.sqrt(np.mean(e * e))),
    "delta_MAE_MPa": float(np.mean(np.abs(e))), "delta_max_abs_MPa": float(np.abs(e).max()),
    "fortran_stdmax_all_zero": bool(np.all(actual.stdmax.to_numpy() == 0.0)),
    "used_rows": int(actual.used.sum()),
}
out = ROOT / "results" / "corrected_symmetry_v2" / "fortran_pytorch_parity_FV1_0641.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
