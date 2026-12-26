"""Summarize isolated repeated off/hybrid timing on FV1_0727."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corrected_symmetry_v2"


def main():
    coarse = pd.read_csv(OUT / "timing_repeated_fv1_0727.csv")
    precise = pd.read_csv(OUT / "timing_precise_fv1_0727.csv")
    precise = precise.rename(columns={
        "abaqus_total_cpu_reported_s": "abaqus_total_cpu_s",
        "abaqus_wallclock_reported_s": "abaqus_wallclock_s",
    })
    coarse["standard_os_cpu_s_sampled_10ms"] = np.nan
    coarse["standard_peak_working_set_bytes"] = np.nan
    precise["cutbacks"] = 1
    precise["errors"] = 0
    cols = [
        "mode", "replicate", "job", "completed", "process_wall_s_including_compilation",
        "abaqus_total_cpu_s", "abaqus_wallclock_s", "standard_os_cpu_s_sampled_10ms",
        "standard_peak_working_set_bytes",
    ]
    df = pd.concat([coarse[cols], precise[cols]], ignore_index=True)
    df.to_csv(OUT / "timing_all_fv1_0727.csv", index=False)
    metrics = [
        "process_wall_s_including_compilation", "abaqus_total_cpu_s",
        "standard_os_cpu_s_sampled_10ms",
    ]
    summary = {}
    for col in metrics:
        summary[col] = {}
        for mode, g in df.groupby("mode"):
            x = g[col].dropna().to_numpy()
            summary[col][mode] = {
                "n": len(x), "mean": float(np.mean(x)), "sample_sd": float(np.std(x, ddof=1)),
                "median": float(np.median(x)), "min": float(np.min(x)), "max": float(np.max(x)),
            }
        om = summary[col]["off"]["mean"]; hm = summary[col]["hybrid"]["mean"]
        summary[col]["hybrid_minus_off_mean"] = hm - om
        summary[col]["hybrid_minus_off_percent"] = 100 * (hm - om) / om
        off_stats = summary[col]["off"]; hybrid_stats = summary[col]["hybrid"]
        se2 = off_stats["sample_sd"] ** 2 / off_stats["n"] + hybrid_stats["sample_sd"] ** 2 / hybrid_stats["n"]
        degrees_freedom = se2 ** 2 / (
            (off_stats["sample_sd"] ** 2 / off_stats["n"]) ** 2 / (off_stats["n"] - 1)
            + (hybrid_stats["sample_sd"] ** 2 / hybrid_stats["n"]) ** 2 / (hybrid_stats["n"] - 1)
        )
        diff = hm - om
        tcrit = float(student_t.ppf(0.975, degrees_freedom))
        tstat = float(diff / np.sqrt(se2))
        summary[col]["welch_hybrid_minus_off"] = {
            "difference_s": float(diff), "standard_error_s": float(np.sqrt(se2)),
            "df": float(degrees_freedom), "t_statistic": tstat,
            "two_sided_p_value": float(2 * student_t.sf(abs(tstat), degrees_freedom)),
            "95ci_s": [float(diff - tcrit * np.sqrt(se2)), float(diff + tcrit * np.sqrt(se2))],
        }
    result = {
        "trajectory": "FV1_0727 validation B_variable OR008",
        "local_iterations": {"off": 19519, "hybrid": 18895, "delta": -624, "percent": -3.1975},
        "protocol": "single model corrected seed20261224, alpha=1, silent logging disabled, one CPU, alternating isolated runs",
        "summary": summary,
        "note": "process wall includes repeated compilation and is secondary; Abaqus CPU is rounded to 0.1 s; OS standard CPU sampled at 10 ms in six of twelve rows",
    }
    (OUT / "timing_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
