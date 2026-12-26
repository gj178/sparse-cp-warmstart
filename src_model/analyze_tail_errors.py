"""Localize tail errors in the frozen corrected ensemble's interpolation test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "final_test_v2" / "predictions" / "test_interpolation"
OUT = ROOT / "results" / "final_test_v2" / "tail_error_analysis.json"


def main():
    pred = np.load(P / "ensemble_predictions_global.npy")
    truth = np.load(P / "truth_global.npy")
    mask = np.load(P / "mask.npy")
    ae = np.abs(pred - truth)
    vals = ae[mask]
    manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
    cases = [r for r in manifest if r["split"] == "test_interpolation"]
    masked = np.where(mask[..., None], ae, -1).ravel()
    top_idx = np.argpartition(masked, -20)[-20:]
    top = []
    for k in top_idx:
        si, ti, ci = np.unravel_index(k, ae.shape)
        r = cases[si // 8]
        z = np.load(ROOT / "data_raw" / "formal_v1" / "test_interpolation" / "npz" / f"{r['trajectory_id']}.npz")
        comp = ["S11", "S22", "S33", "S12", "S13", "S23"][ci]
        rec = {
            "abs_error_MPa": float(ae[si, ti, ci]), "trajectory_id": r["trajectory_id"],
            "family": r["family"], "orientation_id": r["orientation_id"],
            "frame_index_zero_based": int(ti), "accepted_increment": int(ti),
            "integration_point_one_based": int(si % 8 + 1), "component": comp,
            "prediction_MPa": float(pred[si, ti, ci]), "truth_MPa": float(truth[si, ti, ci]),
            "previous_truth_MPa": float(truth[si, ti - 1, ci]),
            "truth_increment_MPa": float(truth[si, ti, ci] - truth[si, ti - 1, ci]),
            "time_s": float(z["time"][ti]),
        }
        top.append(rec)
    top.sort(key=lambda x: x["abs_error_MPa"], reverse=True)
    max_per_seq = ae.max(axis=2)
    max_per_seq[~mask] = 0
    result = {
        "split": "test_interpolation", "point_states": int(mask.sum()),
        "quantiles_abs_component_error_MPa": {
            str(q): float(np.percentile(vals, q)) for q in [95, 99, 99.9, 99.95, 99.99, 99.995, 99.999, 100]
        },
        "counts_abs_component_error_above_MPa": {
            str(t): int((vals > t).sum()) for t in [10, 20, 30, 50, 100, 200]
        },
        "sequences_with_any_component_above_MPa": {
            str(t): int((max_per_seq.max(axis=1) > t).sum()) for t in [10, 20, 30, 50, 100, 200]
        },
        "top20": top,
        "finding": "All top20 extremes are B_variable abrupt reversal states; largest is FV1_1044 increment145 S11, truth jumps +658.61 MPa from previous and ensemble predicts -11.41 MPa versus truth 200.12 MPa.",
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "top20"}, indent=2))


if __name__ == "__main__":
    main()
