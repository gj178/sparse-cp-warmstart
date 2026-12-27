"""Analyze W6 macro-stress-free uniaxial multi-mesh and independent-RVE runs."""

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


def run_stats(root: Path, tempdir: str, job: str) -> dict[str, Any]:
    p = root / tempdir
    msg = (p / (job + ".msg")).read_text(encoding="utf-8", errors="replace")
    sta = (p / (job + ".sta")).read_text(encoding="utf-8", errors="replace")
    console = (p / "console.log").read_text(encoding="utf-8", errors="replace")
    def last(pattern: str) -> float:
        return float(re.findall(pattern, msg)[-1])
    return {
        "job": job,
        "abaqus_job_completed": ("Abaqus JOB " + job + " COMPLETED") in console,
        "sta_completed_successfully": "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta,
        "max_completed_increment": int(max(map(int, re.findall(r"^\s+1\s+(\d+)\s+", sta, flags=re.MULTILINE)))),
        "cutbacks": int(last(r"(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION")),
        "errors": int(last(r"(\d+)\s+ERROR MESSAGES")),
        "abaqus_cpu_s": last(r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)"),
        "abaqus_wallclock_s": last(r"WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)"),
        "evidence_dir_local_ignored": tempdir,
        "evidence_sha256": {"console.log": sha(p / "console.log"), job + ".msg": sha(p / (job + ".msg")), job + ".sta": sha(p / (job + ".sta")), job + ".odb": sha(p / (job + ".odb"))},
    }


def extract_values(d: dict[str, Any]) -> dict[str, Any]:
    local = d["final_local"]
    pct = local["percentiles_pointwise_mises_MPa"]
    actual = d["final_macro_displacements_expected"]["actual"]
    return {
        "final_generalized_axial_reaction": d["final_macro_reference_reactions"]["X1"],
        "mean_S11_MPa": local["mean_cauchy_stress_components_MPa"][0],
        "mean_transverse_or_shear_stress_abs_max_MPa": max(abs(v) for v in local["mean_cauchy_stress_components_MPa"][1:]),
        "mean_mises_MPa": local["mean_pointwise_mises_MPa"],
        "std_mises_MPa": local["std_pointwise_mises_MPa"],
        "p95_mises_MPa": pct["p95"],
        "p99_mises_MPa": pct["p99"],
        "max_mises_MPa": pct["max"],
        "mean_abs_sdv": local["mean_abs_sdv1_to_sdv12"],
        "max_abs_sdv": local["max_abs_sdv1_to_sdv12"],
        "free_macro_Hxy": actual["Y1"],
        "free_macro_Hyy": actual["Y2"],
        "free_macro_Hxz": actual["Z1"],
        "free_macro_Hyz": actual["Z2"],
        "free_macro_Hzz": actual["Z3"],
        "all_outputs_finite": d["all_requested_outputs_finite"],
        "max_macro_error": d["max_abs_macro_reference_displacement_error"],
        "max_equation_residual": d["max_abs_periodic_equation_residual"],
    }


def analyze(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w6"
    mesh_sources = {
        "coarse": (root / "results" / "polycrystal_w5" / "uniaxial_tension_odb.json", "temp_w5_abaqus/uniaxial_tension_fullstress", "uxten2"),
        "medium": (out / "uniaxial_medium30_odb.json", "temp_w6_abaqus/uni_m18", "uxm18"),
        "fine": (out / "uniaxial_fine30_odb.json", "temp_w6_abaqus/uni_f24", "uxf24"),
    }
    meshes: dict[str, Any] = {}
    for level, (summary_path, tempdir, job) in mesh_sources.items():
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        meshes[level] = {"odb_summary": str(summary_path.relative_to(root)).replace("\\", "/"), "odb_summary_sha256": sha(summary_path), "odb_sha256": d["source_odb_sha256"], **extract_values(d), **run_stats(root, tempdir, job)}
    metrics = ["final_generalized_axial_reaction", "mean_S11_MPa", "mean_mises_MPa", "std_mises_MPa", "p95_mises_MPa", "p99_mises_MPa", "max_mises_MPa", "mean_abs_sdv", "max_abs_sdv"]
    mesh_diffs: dict[str, Any] = {}
    fine = meshes["fine"]
    for level in ("coarse", "medium"):
        mesh_diffs[level + "_vs_fine"] = {
            metric: {
                "level_value": meshes[level][metric],
                "fine_value": fine[metric],
                "relative_difference_percent": 100.0 * (meshes[level][metric] / fine[metric] - 1.0),
            }
            for metric in metrics
        }
    indep_sources = {
        "R0": root / "results" / "polycrystal_w5" / "uniaxial_tension_odb.json",
        "I1": out / "uniaxial_ind_i1_odb.json",
        "I2": out / "uniaxial_ind_i2_odb.json",
        "I3": out / "uniaxial_ind_i3_odb.json",
    }
    independent = {case: extract_values(json.loads(path.read_text(encoding="utf-8"))) for case, path in indep_sources.items()}
    independent["R0"].update(run_stats(root, "temp_w5_abaqus/uniaxial_tension_fullstress", "uxten2"))
    for case, dirname, job in (("I1", "uni_i1", "uxi1"), ("I2", "uni_i2", "uxi2"), ("I3", "uni_i3", "uxi3")):
        independent[case].update(run_stats(root, "temp_w6_abaqus/" + dirname, job))
    indep_variation = {}
    for metric in metrics + ["free_macro_Hxy", "free_macro_Hyy", "free_macro_Hxz", "free_macro_Hyz", "free_macro_Hzz"]:
        values = np.asarray([independent[case][metric] for case in ("R0", "I1", "I2", "I3")], dtype=float)
        indep_variation[metric] = {"values_R0_I1_I2_I3": values.tolist(), "mean": float(values.mean()), "sample_sd_ddof1": float(values.std(ddof=1)), "cv_fraction": float(values.std(ddof=1) / abs(values.mean())), "min": float(values.min()), "max": float(values.max()), "range_percent_of_mean": float(100.0 * np.ptp(values) / abs(values.mean()))}
    summary = {
        "schema_version": "polycrystal_w6_uniaxial_validation_analysis_v1",
        "study_id": "PC-W6-UNIAXIAL-MACRO-STRESS-VALIDATION-V1",
        "status": "pilot_multimesh_multiRVE_complete_R2_R3_pending",
        "protocol": "uniaxial macro-stress intended: Hxx=.02t prescribed, five lateral/shear macro DOFs free zero force",
        "meshes": meshes,
        "mesh_relative_differences": mesh_diffs,
        "independent_rves_R0_I1_I2_I3": independent,
        "independent_variation": indep_variation,
        "observations_scope": {
            "independent_unit": "whole RVE",
            "pilot_n_independent": 4,
            "no_final_RVE_representativeness_claim": True,
            "timing_scope": "medium and three independent runs were overlapping on same machine; CPU/wall only completion records, not benchmark",
            "R2_R3_pending": True,
        },
    }
    (out / "uniaxial_validation_analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    summary = analyze(root)
    print(json.dumps({"medium_vs_fine": {k: round(v["relative_difference_percent"], 4) for k, v in summary["mesh_relative_differences"]["medium_vs_fine"].items()}, "indep_cv": {k: round(v["cv_fraction"] * 100, 3) for k, v in summary["independent_variation"].items() if k in ["final_generalized_axial_reaction", "mean_mises_MPa", "p99_mises_MPa"]}}))

