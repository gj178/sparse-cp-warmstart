"""Quantify the W4/W5 initial 30-grain periodic-tension mesh study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .w45_figures import render_mesh_study


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def analyze(root: Path, output_dir: Path) -> dict[str, Any]:
    files = {
        "coarse": output_dir / "pbc_coarse30_tension_odb.json",
        "medium": output_dir / "pbc_medium30_tension_odb.json",
        "fine": output_dir / "pbc_fine30_tension_odb.json",
    }
    data = {level: _load(path) for level, path in files.items()}
    config = _load(root / "configs" / "polycrystal_w45_m05_mesh_study.json")
    runs_doc = _load(output_dir / "abaqus_w45_run_summary.json")
    run_by_level = {row["level"]: row for row in runs_doc["mesh_tension_runs"]}

    curves: dict[str, Any] = {}
    for level, record in data.items():
        history = record["history"]
        time = np.asarray(history["time"], dtype=np.float64)
        macro_u = np.asarray(history["macro_reference_U"], dtype=np.float64)
        macro_rf = np.asarray(history["macro_reference_RF_same_order"], dtype=np.float64)
        curves[level] = {
            "time": time,
            "Hxx": macro_u[:, 0],
            "axial_generalized_reaction": macro_rf[:, 0],
            "mean_S11_MPa": np.asarray(history["mean_cauchy_stress_components_MPa"], dtype=np.float64)[:, 0],
            "mean_mises_MPa": np.asarray(history["mean_pointwise_mises_MPa"], dtype=np.float64),
        }
    fine = curves["fine"]
    grid = np.linspace(0.0, float(fine["Hxx"][-1]), 401)
    fine_interp = np.interp(grid, fine["Hxx"], fine["axial_generalized_reaction"])
    fine_final = float(fine["axial_generalized_reaction"][-1])
    local_names = [
        "mean_pointwise_mises_MPa",
        "std_pointwise_mises_MPa",
        "p95_pointwise_mises",
        "p99_pointwise_mises",
        "max_pointwise_mises",
        "mean_abs_sdv",
        "max_abs_sdv",
    ]

    def local_values(level: str) -> dict[str, float]:
        local = data[level]["final_local"]
        pct = local["percentiles_pointwise_mises_MPa"]
        return {
            "mean_pointwise_mises_MPa": local["mean_pointwise_mises_MPa"],
            "std_pointwise_mises_MPa": local["std_pointwise_mises_MPa"],
            "p95_pointwise_mises": pct["p95"],
            "p99_pointwise_mises": pct["p99"],
            "max_pointwise_mises": pct["max"],
            "mean_abs_sdv": local["mean_abs_sdv1_to_sdv12"],
            "max_abs_sdv": local["max_abs_sdv1_to_sdv12"],
        }

    locals_ = {level: local_values(level) for level in data}
    comparisons: dict[str, Any] = {}
    for level in ("coarse", "medium"):
        curve = curves[level]
        interp = np.interp(grid, curve["Hxx"], curve["axial_generalized_reaction"])
        difference = interp - fine_interp
        local_diff = {}
        for name in local_names:
            difference_local = locals_[level][name] - locals_["fine"][name]
            local_diff[name] = {
                "level_value": locals_[level][name],
                "fine_value": locals_["fine"][name],
                "absolute_difference": float(difference_local),
                "relative_difference_fraction": float(difference_local / abs(locals_["fine"][name])),
                "relative_difference_percent": float(100.0 * difference_local / abs(locals_["fine"][name])),
            }
        comparisons[f"{level}_vs_fine"] = {
            "final_axial_reaction": {
                "level_value": float(curve["axial_generalized_reaction"][-1]),
                "fine_value": fine_final,
                "relative_difference_fraction": float((curve["axial_generalized_reaction"][-1] - fine_final) / abs(fine_final)),
                "relative_difference_percent": float(100.0 * (curve["axial_generalized_reaction"][-1] - fine_final) / abs(fine_final)),
            },
            "global_curve": {
                "samples": len(grid),
                "RMSE_generalized_reaction": float(np.sqrt(np.mean(difference**2))),
                "RMSE_over_fine_final_reaction": float(np.sqrt(np.mean(difference**2)) / abs(fine_final)),
                "max_abs_difference": float(np.max(np.abs(difference))),
                "max_abs_difference_over_fine_final_reaction": float(np.max(np.abs(difference)) / abs(fine_final)),
            },
            "final_local": local_diff,
        }

    sign_rows = {}
    for level in data:
        local = data[level]["final_local"]
        sign_rows[level] = {
            "mean_axial_cauchy_stress_S11_MPa": local["mean_cauchy_stress_components_MPa"][0],
            "mean_pointwise_mises_MPa": local["mean_pointwise_mises_MPa"],
            "mean_abs_sdv": local["mean_abs_sdv1_to_sdv12"],
            "axial_generalized_reaction": float(curves[level]["axial_generalized_reaction"][-1]),
        }
    sign_consistent = all(
        all(value > 0.0 for value in signs.values())
        for signs in sign_rows.values()
    )
    improved = {}
    for name in ["final_reaction"] + local_names:
        if name == "final_reaction":
            coarse_diff = abs(comparisons["coarse_vs_fine"]["final_axial_reaction"]["relative_difference_fraction"])
            medium_diff = abs(comparisons["medium_vs_fine"]["final_axial_reaction"]["relative_difference_fraction"])
        else:
            coarse_diff = abs(comparisons["coarse_vs_fine"]["final_local"][name]["relative_difference_fraction"])
            medium_diff = abs(comparisons["medium_vs_fine"]["final_local"][name]["relative_difference_fraction"])
        improved[name] = {"coarse_abs_relative_difference": coarse_diff, "medium_abs_relative_difference": medium_diff, "medium_closer_to_fine": bool(medium_diff < coarse_diff)}
    meshes = []
    for mesh in config["meshes"]:
        run = run_by_level[mesh["level"]]
        meshes.append(
            {
                **mesh,
                "accepted_frames_including_initial": data[mesh["level"]]["accepted_frames_including_initial"],
                "completed_increments": run["completed_increments"],
                "cutbacks": run["cutbacks"],
                "errors": run["errors"],
                "abaqus_cpu_s": run["abaqus_cpu_s"],
                "abaqus_wallclock_s": run["abaqus_wallclock_s"],
                "all_outputs_finite": data[mesh["level"]]["all_requested_outputs_finite"],
                "max_abs_macro_reference_displacement_error": data[mesh["level"]]["max_abs_macro_reference_displacement_error"],
                "max_abs_periodic_equation_residual": data[mesh["level"]]["max_abs_periodic_equation_residual"],
                "final_local": locals_[mesh["level"]],
                "final_macro": {
                    "Hxx": float(curves[mesh["level"]]["Hxx"][-1]),
                    "axial_generalized_reaction": float(curves[mesh["level"]]["axial_generalized_reaction"][-1]),
                    "mean_S11_MPa": float(curves[mesh["level"]]["mean_S11_MPa"][-1]),
                },
            }
        )
    summary = {
        "schema_version": "polycrystal_w45_mesh_analysis_v1",
        "study_id": config["study_id"],
        "status": "initial_three_grid_observations_pending_R2_gate_review",
        "scope": {
            "grain_count": 30,
            "path": "periodic macro-strain tension ramp Hxx=0.02*t, Hyy=Hzz=-0.006*t",
            "reference": "fine N=24 for differences",
            "no_declared_pass_fail_threshold": True,
            "RVE_representativeness_not_assessed": True,
            "local_newton_iterations_not_available_in_offline_binary": True,
            "timing_is_single_run_not_benchmark": True,
        },
        "meshes": meshes,
        "comparisons": comparisons,
        "sign_consistency": {"required": config["comparison_plan"]["sign_consistency"], "rows": sign_rows, "all_four_positive_on_all_three_meshes": sign_consistent},
        "mesh_refinement_improvement_counts": {"metrics_compared": len(improved), "medium_abs_error_smaller_than_coarse": sum(1 for row in improved.values() if row["medium_closer_to_fine"]), "details": improved},
        "interpretation": "First raw three-grid observations for one grain count and one periodic tension ramp. Global axial reaction is close across grids; local positive tail/extreme metrics are more mesh-sensitive. Report raw differences to R2 and set convergence tolerances prospectively; do not label a passing mesh solely from these numbers.",
        "source_files": {level: {"path": str(path.relative_to(root)).replace("\\", "/"), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for level, path in files.items()},
    }
    _write_json(output_dir / "m05_mesh_analysis.json", summary)
    render_mesh_study(output_dir, summary, output_dir / "fig_w45_mesh_tension")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "results" / "polycrystal_w45")
    args = parser.parse_args()
    output = args.out if args.out.is_absolute() else root / args.out
    summary = analyze(root, output)
    print(json.dumps({"study_id": summary["study_id"], "medium_closer_count": summary["mesh_refinement_improvement_counts"]["medium_abs_error_smaller_than_coarse"], "metrics": summary["mesh_refinement_improvement_counts"]["metrics_compared"]}))


if __name__ == "__main__":
    main()

