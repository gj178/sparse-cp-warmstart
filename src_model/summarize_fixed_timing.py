"""Summarize alternating off/gated timing on the fixed N=96 FV1_0890 case."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gated_online_v3"
METRICS = [
    "process_wall_s",
    "standard_os_cpu_s",
    "abaqus_cpu_reported_s",
]


def main():
    timing = pd.read_csv(OUT / "timing_FV1_0890.csv")
    summary_path = (
        ROOT
        / "results"
        / "large_increment_v3"
        / "cohort"
        / "fixed96_by_trajectory.csv"
    )
    pair = pd.read_csv(summary_path).set_index("trajectory").loc["FV1_0890"]
    off = timing[timing["mode"] == "off"].sort_values("replicate")
    hybrid = timing[timing["mode"] == "hybrid"].sort_values("replicate")
    assert len(off) == len(hybrid) == 8
    assert np.array_equal(off.replicate.to_numpy(), np.arange(1, 9))
    assert np.array_equal(hybrid.replicate.to_numpy(), np.arange(1, 9))
    assert bool(off.ok.all()) and bool(hybrid.ok.all())
    metrics = {}
    for metric in METRICS:
        negative = off[metric].to_numpy(float)
        positive = hybrid[metric].to_numpy(float)
        delta = positive - negative
        metrics[metric] = {
            "off_mean": float(np.mean(negative)),
            "off_sd": float(np.std(negative, ddof=1)),
            "off_median": float(np.median(negative)),
            "hybrid_mean": float(np.mean(positive)),
            "hybrid_sd": float(np.std(positive, ddof=1)),
            "hybrid_median": float(np.median(positive)),
            "paired_difference_mean": float(np.mean(delta)),
            "paired_difference_sd": float(np.std(delta, ddof=1)),
            "difference_percent": float(
                100.0 * (np.mean(positive) - np.mean(negative)) / np.mean(negative)
            ),
            "welch_p": float(
                stats.ttest_ind(positive, negative, equal_var=False).pvalue
            ),
            "paired_p": float(stats.ttest_rel(positive, negative).pvalue),
        }
    result = {
        "trajectory": "FV1_0890",
        "setting": (
            "constant N=96 grid; OR040 variable-amplitude calibration path; "
            "alternating off vs hybrid, 8 pairs"
        ),
        "n_per_mode": 8,
        "all_jobs_successful": True,
        "local_iterations_baseline": int(pair.baseline_local_iters),
        "local_iterations_gated": int(pair.intervention_local_iters),
        "local_saved": int(-pair.delta_iters),
        "local_percent": float(
            100.0
            * (pair.intervention_local_iters - pair.baseline_local_iters)
            / pair.baseline_local_iters
        ),
        "gated_states_used": int(pair.accepted_states),
        "metrics": metrics,
    }
    (OUT / "timing_fixed96_FV1_0890_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
