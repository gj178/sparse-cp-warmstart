"""Summarize alternating persistence/damped-extrapolation timing on FV1_0861."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "boundary_method_2026"
METRICS = ["process_wall_s", "standard_os_cpu_s", "abaqus_cpu_reported_s"]


def main():
    timing = pd.read_csv(OUT / "timing_classical_FV1_0861.csv")
    off = timing[timing["mode"] == "off"].sort_values("replicate")
    damped = timing[timing["mode"] == "damped"].sort_values("replicate")
    assert len(off) == len(damped) == 8
    assert np.array_equal(off.replicate.to_numpy(), np.arange(1, 9))
    assert np.array_equal(damped.replicate.to_numpy(), np.arange(1, 9))
    assert bool(off.ok.all()) and bool(damped.ok.all())
    rows = pd.read_csv(OUT / "confirmatory_by_trajectory.csv")
    pair = rows[(rows.method == "classical_beta050") &
                (rows.trajectory == "FV1_0861")].iloc[0]
    metrics = {}
    for metric in METRICS:
        a = off[metric].to_numpy(float)
        b = damped[metric].to_numpy(float)
        diff = b - a
        metrics[metric] = {
            "off_mean": float(a.mean()),
            "off_sd": float(a.std(ddof=1)),
            "off_median": float(np.median(a)),
            "damped_mean": float(b.mean()),
            "damped_sd": float(b.std(ddof=1)),
            "damped_median": float(np.median(b)),
            "paired_difference_mean": float(diff.mean()),
            "paired_difference_sd": float(diff.std(ddof=1)),
            "difference_percent": float(100 * (b.mean() - a.mean()) / a.mean()),
            "welch_p": float(stats.ttest_ind(b, a, equal_var=False).pvalue),
            "paired_p": float(stats.ttest_rel(b, a).pvalue),
        }
    result = {
        "trajectory": "FV1_0861",
        "family": "C_symmetric",
        "orientation": "OR060",
        "setting": (
            "confirmatory fixed N=96; alternating off versus beta=0.5 damped "
            "extrapolation; eight pairs; selected post hoc as largest damped saving"
        ),
        "n_per_mode": 8,
        "all_jobs_successful": True,
        "local_iterations_persistence": int(pair.baseline_local_iters),
        "local_iterations_damped": int(pair.intervention_local_iters),
        "local_saved": int(-pair.delta_iters),
        "local_percent": float(
            100 * (pair.intervention_local_iters - pair.baseline_local_iters)
            / pair.baseline_local_iters
        ),
        "metrics": metrics,
    }
    (OUT / "timing_classical_FV1_0861_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
