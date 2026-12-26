"""Evaluate the five corrected signed-slip symmetry models on validation.

The calibration and sealed test splits are not loaded.  Metrics are computed
from saved physical stress predictions and the original validation HDF5.
Confidence intervals resample whole trajectories, not correlated point rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corrected_symmetry_v2"
SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]


def mises(a):
    return np.sqrt(
        0.5 * ((a[..., 0] - a[..., 1]) ** 2 + (a[..., 1] - a[..., 2]) ** 2 + (a[..., 2] - a[..., 0]) ** 2)
        + 3 * (a[..., 3] ** 2 + a[..., 4] ** 2 + a[..., 5] ** 2)
    )


def metric(pred, truth, mask):
    e = (pred - truth)[mask]
    ae = np.abs(e)
    em = mises(pred[mask]) - mises(truth[mask])
    return {
        "n_point_states": int(mask.sum()),
        "component_rmse_MPa": float(np.sqrt(np.mean(e * e))),
        "component_mae_MPa": float(np.mean(ae)),
        "mises_rmse_MPa": float(np.sqrt(np.mean(em * em))),
        "p95_abs_MPa": float(np.percentile(ae, 95)),
        "p99_abs_MPa": float(np.percentile(ae, 99)),
        "max_abs_MPa": float(ae.max()),
    }


def main():
    manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
    cal = {r["trajectory_id"]: r for r in manifest}
    ids = [r["trajectory_id"] for r in manifest if r["split"] == "validation"]
    with h5py.File(ROOT / "data_raw" / "formal_v1" / "validation" / "validation_dataset_v1.h5", "r") as h:
        lengths = [len(h["trajectories"][pid]["time"]) for pid in ids]
        truth = np.zeros((len(ids) * 8, max(lengths), 6), np.float32)
        mask = np.zeros(truth.shape[:2], bool)
        for i, pid in enumerate(ids):
            s = h["trajectories"][pid]["stress_ip"][:]
            for ip in range(8):
                truth[i * 8 + ip, : lengths[i]] = s[:, ip, :]
                mask[i * 8 + ip, 1 : lengths[i]] = True
    preds = {}
    per_seed = []
    for seed in SEEDS:
        p = np.load(OUT / f"seed_{seed}" / "cubic_symmetry_validation_predictions_global.npy")
        preds[seed] = p
        per_seed.append({"seed": seed, **metric(p, truth, mask)})
    ensemble = np.mean([preds[s] for s in SEEDS], axis=0)
    result = {"per_seed": per_seed, "ensemble": metric(ensemble, truth, mask)}
    # Archived controls: non-symmetric residual GRU and the sign-incorrect
    # five-seed augmentation.  They are read only for paired comparison.
    base_path = ROOT / "results" / "adjustment_v2_corrected" / "gru64_residual_validation_predictions_global.npy"
    baseline = np.load(base_path)
    old_paths = [
        ROOT / "results" / "week9" / "cubic_symmetry_validation_predictions_global.npy",
        *[ROOT / "results" / "week9" / f"symmetry_seed_{s}" / "cubic_symmetry_validation_predictions_global.npy" for s in SEEDS[1:]],
    ]
    old_ensemble = np.mean([np.load(p) for p in old_paths], axis=0)
    result["archived_controls"] = {
        "nonsymmetric_single_seed20261224": metric(baseline, truth, mask),
        "permutation_only_old_ensemble_NOT_VALID_SYMMETRY": metric(old_ensemble, truth, mask),
    }
    # Trajectory-level paired resampling for ensemble point metrics.
    rng = np.random.default_rng(20261226)
    nt = len(ids)
    boot = []
    boot_baseline_gain = []
    boot_old_gain = []
    def rmse(arr, rows):
        mm = mask[rows]; ee = (arr[rows] - truth[rows])[mm]
        return np.sqrt(np.mean(ee * ee))
    for _ in range(2000):
        sel = rng.integers(0, nt, nt)
        rows = np.concatenate([np.arange(i * 8, (i + 1) * 8) for i in sel])
        mm = mask[rows]; ee = (ensemble[rows] - truth[rows])[mm]
        boot.append([np.sqrt(np.mean(ee * ee)), np.mean(np.abs(ee))])
        boot_baseline_gain.append(rmse(baseline, rows) - rmse(ensemble, rows))
        boot_old_gain.append(rmse(old_ensemble, rows) - rmse(ensemble, rows))
    boot = np.asarray(boot)
    result["ensemble_trajectory_bootstrap_95ci"] = {
        "component_rmse_MPa": np.quantile(boot[:, 0], [0.025, 0.975]).tolist(),
        "component_mae_MPa": np.quantile(boot[:, 1], [0.025, 0.975]).tolist(),
        "resampling_unit": "whole validation trajectory; 8 IP rows move together",
        "replicates": 2000,
    }
    result["paired_trajectory_bootstrap_gain"] = {
        "corrected_ensemble_minus_nonsymmetric_single_RMSE_reduction_MPa": np.quantile(boot_baseline_gain, [0.025, 0.975]).tolist(),
        "corrected_minus_old_permutation_only_ensemble_RMSE_reduction_MPa": np.quantile(boot_old_gain, [0.025, 0.975]).tolist(),
        "positive_gain_fraction_bootstrap": {
            "vs_nonsymmetric": float(np.mean(np.asarray(boot_baseline_gain) > 0)),
            "vs_old_permutation_only": float(np.mean(np.asarray(boot_old_gain) > 0)),
        },
        "interpretation": "paired whole-trajectory bootstrap; positive value means corrected model has lower RMSE",
    }
    # Per trajectory RMSE and family summary.
    rows = []
    for i, pid in enumerate(ids):
        rr = np.arange(i * 8, (i + 1) * 8)
        mm = mask[rr]
        ee = (ensemble[rr] - truth[rr])[mm]
        rows.append({"trajectory_id": pid, "family": cal[pid]["family"],
                     "rmse_MPa": float(np.sqrt(np.mean(ee * ee))),
                     "mae_MPa": float(np.mean(np.abs(ee)))})
    pd.DataFrame(rows).to_csv(OUT / "corrected_ensemble_by_trajectory.csv", index=False)
    fam = pd.DataFrame(rows).groupby("family").agg(
        trajectories=("trajectory_id", "size"),
        mean_trajectory_rmse_MPa=("rmse_MPa", "mean"),
        worst_trajectory_rmse_MPa=("rmse_MPa", "max"),
    ).reset_index()
    fam.to_csv(OUT / "corrected_ensemble_by_family.csv", index=False)
    result["families"] = fam.to_dict(orient="records")
    (OUT / "corrected_ensemble_validation_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
