"""Evaluate the unsigned W5 convergence-gate proposal against raw mesh results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _value(comparison: dict[str, Any], metric: str) -> float:
    if metric == "final_axial_reaction":
        return abs(comparison["final_axial_reaction"]["relative_difference_fraction"])
    if metric == "global_curve_RMSE_over_fine_final_reaction":
        return abs(comparison["global_curve"]["RMSE_over_fine_final_reaction"])
    return abs(comparison["final_local"][metric]["relative_difference_fraction"])


def evaluate(root: Path) -> dict[str, Any]:
    config_path = root / "configs" / "polycrystal_w5_convergence_gate_proposal.json"
    evidence_path = root / "results" / "polycrystal_w45" / "m05_mesh_analysis.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    analysis = json.loads(evidence_path.read_text(encoding="utf-8"))
    evaluations: dict[str, Any] = {}
    for level in ("coarse", "medium"):
        comparison = analysis["comparisons"][f"{level}_vs_fine"]
        rows = []
        for requirement in config["requirements"]:
            metric = requirement["metric"]
            value = _value(comparison, metric)
            threshold = requirement.get("threshold_abs_relative_difference", requirement.get("threshold_absolute"))
            rows.append(
                {
                    "metric": metric,
                    "observed_abs_metric": value,
                    "threshold": threshold,
                    "pass": value <= threshold,
                    "rationale": requirement["rationale"],
                }
            )
        evaluations[level] = {
            "requirements": rows,
            "all_metric_thresholds_pass": all(row["pass"] for row in rows),
            "failed_metrics": [row["metric"] for row in rows if not row["pass"]],
        }
    sign_pass = bool(analysis["sign_consistency"]["all_four_positive_on_all_three_meshes"])
    would_pass_medium = evaluations["medium"]["all_metric_thresholds_pass"] and sign_pass
    result = {
        "schema_version": "polycrystal_w5_convergence_gate_evaluation_v1",
        "gate_id": config["gate_id"],
        "official_status": "pending_R2_signature_no_official_pass_or_fail",
        "config": "configs/polycrystal_w5_convergence_gate_proposal.json",
        "config_sha256": sha(config_path),
        "evidence": "results/polycrystal_w45/m05_mesh_analysis.json",
        "evidence_sha256": sha(evidence_path),
        "provenance_warning": config["provenance_warning"],
        "sign_consistency_pass": sign_pass,
        "medium_candidate_would_pass_if_signed_unchanged": would_pass_medium,
        "medium_failed_metrics": evaluations["medium"]["failed_metrics"],
        "coarse_example_would_pass": evaluations["coarse"]["all_metric_thresholds_pass"] and sign_pass,
        "coarse_failed_metrics": evaluations["coarse"]["failed_metrics"],
        "evaluations": evaluations,
        "interpretation": "This executable evaluation shows what the proposed thresholds would decide on the already-observed same data. It cannot substitute for R2 signature or pre-registration and does not validate other paths/grain counts/RVEs.",
    }
    output = root / "results" / "polycrystal_w5" / "convergence_gate_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = evaluate(root)
    print(json.dumps({"official": result["official_status"], "medium_would_pass": result["medium_candidate_would_pass_if_signed_unchanged"], "coarse_would_pass": result["coarse_example_would_pass"], "coarse_failed": result["coarse_failed_metrics"]}))

