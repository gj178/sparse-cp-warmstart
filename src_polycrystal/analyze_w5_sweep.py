"""Summarize W5 grain-count and independent-RVE sensitivity runs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w5"
    out45 = root / "results" / "polycrystal_w45"
    sources = {
        "GC030": (out45 / "pbc_coarse30_tension_odb.json", "pbcten", root / "temp_w45_abaqus" / "solve_pbc_tension"),
        "GC060": (out / "sweep_gc060_odb.json", "gc060", root / "temp_w5_abaqus" / "sweep_gc060"),
        "GC100": (out / "sweep_gc100_odb.json", "gc100", root / "temp_w5_abaqus" / "sweep_gc100"),
        "IND030": (out / "sweep_ind030_odb.json", "ind030", root / "temp_w5_abaqus" / "sweep_ind030"),
    }
    rows: dict[str, Any] = {}
    for case, (summary_path, job, tempdir) in sources.items():
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        local = d["final_local"]
        pct = local["percentiles_pointwise_mises_MPa"]
        message = (tempdir / (job + ".msg")).read_text(encoding="utf-8", errors="replace")
        console = (tempdir / "console.log").read_text(encoding="utf-8", errors="replace")
        sta = (tempdir / (job + ".sta")).read_text(encoding="utf-8", errors="replace")
        def last(pattern: str) -> float:
            return float(re.findall(pattern, message)[-1])
        rows[case] = {
            "execution_completed": ("Abaqus JOB " + job + " COMPLETED") in console and "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta,
            "accepted_frames": d["accepted_frames_including_initial"],
            "completed_increments": int(max(map(int, re.findall(r"^\s+1\s+(\d+)\s+", sta, flags=re.MULTILINE)))),
            "cutbacks": int(last(r"(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION")),
            "errors": int(last(r"(\d+)\s+ERROR MESSAGES")),
            "abaqus_cpu_s": last(r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)"),
            "abaqus_wallclock_s": last(r"WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)"),
            "all_outputs_finite": d["all_requested_outputs_finite"],
            "max_macro_error": d["max_abs_macro_reference_displacement_error"],
            "max_equation_residual": d["max_abs_periodic_equation_residual"],
            "final_axial_generalized_reaction": d["final_macro_reference_reactions"]["X1"],
            "final_mean_S11_MPa": local["mean_cauchy_stress_components_MPa"][0],
            "final_mean_S22_MPa": local["mean_cauchy_stress_components_MPa"][1],
            "final_mean_S33_MPa": local["mean_cauchy_stress_components_MPa"][2],
            "mean_mises_MPa": local["mean_pointwise_mises_MPa"],
            "std_mises_MPa": local["std_pointwise_mises_MPa"],
            "p95_mises_MPa": pct["p95"],
            "p99_mises_MPa": pct["p99"],
            "max_mises_MPa": pct["max"],
            "mean_abs_sdv": local["mean_abs_sdv1_to_sdv12"],
            "max_abs_sdv": local["max_abs_sdv1_to_sdv12"],
            "odb_summary": str(summary_path.relative_to(root)).replace("\\", "/"),
            "odb_summary_sha256": sha(summary_path),
            "odb_sha256": d["source_odb_sha256"],
            "local_log_sha256": {"console.log": sha(tempdir / "console.log"), job + ".msg": sha(tempdir / (job + ".msg")), job + ".sta": sha(tempdir / (job + ".sta"))},
        }
    metrics = ["final_axial_generalized_reaction", "final_mean_S11_MPa", "mean_mises_MPa", "std_mises_MPa", "p95_mises_MPa", "p99_mises_MPa", "max_mises_MPa", "mean_abs_sdv", "max_abs_sdv"]
    reference = rows["GC030"]
    differences: dict[str, Any] = {}
    for case in ("GC060", "GC100", "IND030"):
        differences[case + "_vs_GC030"] = {
            metric: {
                "value": rows[case][metric],
                "reference": reference[metric],
                "relative_difference_percent": 100.0 * (rows[case][metric] / reference[metric] - 1.0),
            }
            for metric in metrics
        }
    grain_values = {metric: [rows[case][metric] for case in ("GC030", "GC060", "GC100")] for metric in metrics}
    grain_span = {metric: {"min": min(values), "max": max(values), "max_over_min_minus_one_percent": 100.0 * (max(values) / min(values) - 1.0)} for metric, values in grain_values.items()}
    result = {
        "schema_version": "polycrystal_w5_grain_independent_rve_analysis_v1",
        "study_id": "PC-W5-GRAIN-RVE-SENSITIVITY-V1",
        "status": "coarse_fixed_protocol_sensitivity_complete_not_RVE_convergence",
        "protocol": "W45_PBC_TENSION fixed Hxx=.02t,Hyy=Hzz=-.006t at N=12 offline Oxford material11",
        "cases": rows,
        "differences_from_original_30": differences,
        "grain_count_30_60_100_spread": grain_span,
        "observations": [
            "All four cases complete 25 increments with one cutback and zero errors; fields are finite and periodic constraints close.",
            "Across nested-site 30/60/100 coarse cases, final generalized axial reaction spans about 0.25%, mean Mises about 0.88%, while p99 Mises and mean slip vary by a few percent and do not change monotonically.",
            "The one independent 30-grain replicate differs from original 30 by about -0.62% in final generalized reaction and -6.1% in mean Mises, larger scatter than mesh or grain-count changes seen here.",
            "One independent replicate estimates only a single realization contrast and cannot quantify variance, confidence interval, or RVE representativeness. Multiple independent RVEs per grain count remain required."
        ],
    }
    (out / "grain_independent_rve_analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = analyze(root)
    print(json.dumps({"cases": len(result["cases"]), "rve_vs_original_mean_mises_percent": result["differences_from_original_30"]["IND030_vs_GC030"]["mean_mises_MPa"]["relative_difference_percent"]}))

