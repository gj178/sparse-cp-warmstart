"""Independent PyTorch reference for the fixed-size Fortran GRU predictor.

The script reads CSVs written by the instrumented Abaqus/Fortran UMAT and
compares them with the saved online features and the three PyTorch models.
It is validation-only: no fitted parameters are changed here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import logm
from torch import nn

ROOT = Path(r"D:\lunwen")
CAPTURE = ROOT / "results" / "online_feature_capture"
SEEDS = (20261224, 20261226, 20261228)
PATHS = (
    ROOT / "models" / "adjustment_v2_corrected" / "gru64_residual.pt",
    ROOT / "models" / "ensemble_v2" / "seed_20261226" / "gru64_residual.pt",
    ROOT / "models" / "ensemble_v2" / "seed_20261228" / "gru64_residual.pt",
)


class GRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(30, 64, batch_first=True)
        self.head = nn.Linear(64, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gru(x)[0])


def mat(v: np.ndarray) -> np.ndarray:
    m = np.zeros(v.shape[:-1] + (3, 3))
    m[..., 0, 0] = v[..., 0]
    m[..., 1, 1] = v[..., 1]
    m[..., 2, 2] = v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def vec(m: np.ndarray) -> np.ndarray:
    return np.stack(
        [m[..., 0, 0], m[..., 1, 1], m[..., 2, 2],
         m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]],
        axis=-1,
    )


def crystal_stress(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    return vec(g @ mat(v) @ np.swapaxes(g, -1, -2))


def sample_stress_from_crystal(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    return vec(np.swapaxes(g, -1, -2) @ mat(v) @ g)


def crystal_strain_eng(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    m = mat(v)
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3] / 2
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4] / 2
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5] / 2
    c = g @ m @ np.swapaxes(g, -1, -2)
    return np.stack(
        [c[..., 0, 0], c[..., 1, 1], c[..., 2, 2],
         2 * c[..., 0, 1], 2 * c[..., 0, 2], 2 * c[..., 1, 2]],
        axis=-1,
    )


def build_reference() -> dict[str, np.ndarray]:
    d = pd.read_csv(CAPTURE / "online_states.csv").sort_values(["kinc", "npt"])
    k_count, n_ip = int(d.kinc.max()), 8
    dstran = np.stack(
        [d[f"dstran{i}"].to_numpy(float).reshape(k_count, n_ip) for i in range(1, 7)],
        axis=2,
    )
    prev_s = np.stack(
        [d[f"prev_sigma{i}"].to_numpy(float).reshape(k_count, n_ip) for i in range(1, 7)],
        axis=2,
    )
    prev_sdv = np.stack(
        [d[f"prev_sdv{i}"].to_numpy(float).reshape(k_count, n_ip) for i in range(1, 13)],
        axis=2,
    )
    f = np.zeros((k_count, n_ip, 3, 3))
    g = np.zeros_like(f)
    for t in range(k_count):
        for ip in range(n_ip):
            row = d[(d.kinc == t + 1) & (d.npt == ip + 1)].iloc[0]
            f[t, ip] = np.array(
                [[row[f"dfgrd1_{a}{b}"] for b in (1, 2, 3)] for a in (1, 2, 3)]
            )
            g[t, ip] = np.array(
                [[row[f"prev_gmat{a}{b}"] for b in (1, 2, 3)] for a in (1, 2, 3)]
            )

    le = np.zeros((k_count, n_ip, 6))
    for t in range(k_count):
        for ip in range(n_ip):
            h = 0.5 * logm(f[t, ip] @ f[t, ip].T).real
            le[t, ip] = [h[0, 0], h[1, 1], h[2, 2],
                         2 * h[0, 1], 2 * h[0, 2], 2 * h[1, 2]]
    ps = crystal_stress(prev_s, g)
    lec = crystal_strain_eng(le, g)
    dlec = crystal_strain_eng(dstran, g)
    norm = json.loads(
        (ROOT / "results" / "adjustment_v2_corrected" /
         "train_only_residual_normalizer.json").read_text()
    )
    fields = [
        "prev_stress_mean", "prev_stress_scale",
        "current_LE_mean", "current_LE_scale",
        "delta_LE_mean", "delta_LE_scale",
        "prev_SDV_mean", "prev_SDV_scale",
        "delta_stress_mean", "delta_stress_scale",
    ]
    m_ps, s_ps, m_le, s_le, m_dle, s_dle, m_sd, s_sd, m_ds, s_ds = [
        np.array(norm[name]) for name in fields
    ]
    x = np.concatenate(
        [(ps - m_ps) / s_ps, (lec - m_le) / s_le,
         (dlec - m_dle) / s_dle, (prev_sdv - m_sd) / s_sd],
        axis=2,
    ).astype(np.float32)
    # The zero state is an actual first GRU input, not merely h=0.
    xseq = np.concatenate([np.zeros((1, n_ip, 30), np.float32), x], axis=0)
    inp = torch.from_numpy(xseq.transpose(1, 0, 2))
    preds_crystal = []
    with torch.no_grad():
        for path in PATHS:
            model = GRU()
            state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
            model.load_state_dict(state)
            model.eval()
            pred = model(inp).numpy() * s_ds.astype(np.float32) + m_ds.astype(np.float32)
            preds_crystal.append(pred.transpose(1, 0, 2))  # [t, ip, 6]
    deltas = np.zeros((k_count, n_ip, 3, 6), np.float32)
    for m in range(3):
        for t in range(k_count):
            for ip in range(n_ip):
                deltas[t, ip, m] = sample_stress_from_crystal(
                    preds_crystal[m][t + 1, ip].astype(float), g[t, ip]
                )
    stdmax = np.sqrt(
        ((deltas - deltas.mean(axis=2, keepdims=True)) ** 2).mean(axis=2)
    ).max(axis=2)
    return {
        "x": x,
        "prev_stress": prev_s,
        "deltas": deltas,
        "mean_delta": deltas.mean(axis=2),
        "stdmax": stdmax,
    }


def summarize(csv_path: Path, ref: dict[str, np.ndarray]) -> dict:
    actual = pd.read_csv(csv_path)
    expected_delta = ref["mean_delta"].reshape(-1, 6)
    expected_std = ref["stdmax"].reshape(-1)
    actual_delta = actual[[f"delta{i}" for i in range(1, 7)]].to_numpy()
    err = actual_delta - expected_delta
    delta_rows = {
        "rmse_MPa": float(np.sqrt(np.mean(err ** 2))),
        "mae_MPa": float(np.mean(np.abs(err))),
        "max_abs_MPa": float(np.max(np.abs(err))),
        "per_component_rmse_MPa": np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
    }
    if len(actual) != len(expected_std):
        raise ValueError(f"row mismatch: actual={len(actual)} expected={len(expected_std)}")
    # Gate 1 is the original conformal risk rule; gate 2 is the conservative
    # low-disagreement band used by the hybrid experiment.
    risk_accept = 1.9018354740120136 * expected_std <= 4.0
    operational_accept = risk_accept & (expected_std <= 0.45)
    actual_accept = actual["accept"].to_numpy(dtype=bool)
    return {
        "rows": len(actual),
        "delta_vs_pytorch": delta_rows,
        "stdmax_vs_pytorch": {
            "rmse_MPa": float(np.sqrt(np.mean((actual.stdmax.to_numpy() - expected_std) ** 2))),
            "mae_MPa": float(np.mean(np.abs(actual.stdmax.to_numpy() - expected_std))),
            "max_abs_MPa": float(np.max(np.abs(actual.stdmax.to_numpy() - expected_std))),
        },
        "acceptance_actual": int(actual_accept.sum()),
        "acceptance_expected_risk_gate": int(risk_accept.sum()),
        "acceptance_expected_operational_gate": int(operational_accept.sum()),
        "acceptance_bits_match_operational_gate": bool(np.array_equal(actual_accept, operational_accept)),
        "local_iters_sum": int(actual.local_iters.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--save-reference", action="store_true")
    args = parser.parse_args()
    ref = build_reference()
    if args.save_reference:
        np.savez_compressed(
            ROOT / "results" / "online_predict" / "pytorch_reference_FV1_0641.npz",
            x=ref["x"], prev_stress=ref["prev_stress"],
            deltas=ref["deltas"], mean_delta=ref["mean_delta"], stdmax=ref["stdmax"],
        )
    report = summarize(args.csv, ref)
    out = args.csv.with_suffix(".validation.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
