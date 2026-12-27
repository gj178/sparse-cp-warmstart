"""Assess the W5 homogeneous cubic-elastic periodic patch test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def analyze(root: Path) -> dict[str, object]:
    out = root / "results" / "polycrystal_w5"
    config = json.loads((root / "configs" / "polycrystal_w5_elastic_patch.json").read_text(encoding="utf-8"))
    odb = json.loads((out / "patch_odb_summary.json").read_text(encoding="utf-8"))
    labels = ["S11", "S22", "S33", "S12", "S13", "S23"]
    measured = odb["final_local"]["mean_cauchy_stress_components_MPa"]
    analytic = [config["analytic_small_strain_stress_MPa"][name] for name in labels]
    differences = {name: float(value - target) for name, value, target in zip(labels, measured, analytic)}
    tolerance = float(config["tolerance_MPa"])
    uniformity_tolerance = float(config["uniformity_tolerance_MPa"])
    max_deviation = max(odb["final_local"]["max_abs_deviation_cauchy_stress_components_MPa"])
    mises_measured = odb["final_local"]["mean_pointwise_mises_MPa"]
    mises_target = config["analytic_small_strain_stress_MPa"]["Mises"]
    checks = {
        "all_fields_finite": odb["all_requested_outputs_finite"],
        "macro_reference_displacement_within_1e-10": odb["max_abs_macro_reference_displacement_error"] < 1e-10,
        "periodic_equation_residual_within_1e-10": odb["max_abs_periodic_equation_residual"] < 1e-10,
        "all_stress_components_within_tolerance": all(abs(value) <= tolerance for value in differences.values()),
        "mises_within_tolerance": abs(mises_measured - mises_target) <= tolerance,
        "stress_spatial_uniformity_within_tolerance": max_deviation <= uniformity_tolerance,
        "no_plastic_slip_activated": odb["final_local"]["max_abs_sdv1_to_sdv12"] < 1e-12,
    }
    result = {
        "schema_version": "polycrystal_w5_elastic_patch_result_v1",
        "study_id": config["study_id"],
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "applied_H": config["applied_macro_displacement_gradient"],
        "analytic_stress_MPa": dict(zip(labels, analytic)),
        "measured_mean_stress_MPa": dict(zip(labels, measured)),
        "absolute_difference_MPa": differences,
        "max_abs_component_difference_MPa": max(abs(value) for value in differences.values()),
        "analytic_mises_MPa": mises_target,
        "measured_mean_pointwise_mises_MPa": mises_measured,
        "mises_absolute_difference_MPa": abs(mises_measured - mises_target),
        "max_abs_spatial_deviation_any_component_MPa": max_deviation,
        "stress_std_components_MPa": dict(zip(labels, odb["final_local"]["std_cauchy_stress_components_MPa"])),
        "max_abs_sdv": odb["final_local"]["max_abs_sdv1_to_sdv12"],
        "macro_error": odb["max_abs_macro_reference_displacement_error"],
        "periodic_equation_residual": odb["max_abs_periodic_equation_residual"],
        "frames_including_initial": odb["accepted_frames_including_initial"],
        "tolerance_MPa": tolerance,
        "uniformity_tolerance_MPa": uniformity_tolerance,
        "source_summary": "results/polycrystal_w5/patch_odb_summary.json",
        "source_summary_sha256": hashlib.sha256((out / "patch_odb_summary.json").read_bytes()).hexdigest(),
        "interpretation": "Uniform single-crystal orientation under small combined normal/shear periodic macro-gradient reproduces cubic Hookean stresses and spatially uniform fields. This validates elastic kinematics, periodic transfer, orientation convention and stress sign/units; it does not validate finite plastic accuracy.",
    }
    (out / "patch_test_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = analyze(root)
    print(json.dumps({"status": result["status"], "max_component_diff_MPa": result["max_abs_component_difference_MPa"], "max_spatial_deviation_MPa": result["max_abs_spatial_deviation_any_component_MPa"]}))

