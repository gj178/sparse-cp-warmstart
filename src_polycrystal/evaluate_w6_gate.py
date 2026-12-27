"""Evaluate unsigned W6 uniaxial gate draft and compare with between-RVE CV."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / "polycrystal_w6"
    cfg_path = root / "configs" / "polycrystal_w6_uniaxial_gate_proposal.json"
    analysis_path = out / "uniaxial_validation_analysis.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    evaluations = {}
    for level in ("coarse", "medium"):
        diffs = analysis["mesh_relative_differences"][level + "_vs_fine"]
        rows = []
        for req in cfg["requirements"]:
            metric = req["metric"]
            observed = abs(diffs[metric]["relative_difference_percent"])
            rows.append({"metric": metric, "observed_abs_relative_percent": observed, "threshold_abs_relative_percent": req["threshold_abs_relative_percent"], "pass_if_signed": observed <= req["threshold_abs_relative_percent"], "between_RVE_cv_percent": 100.0 * analysis["independent_variation"][metric]["cv_fraction"]})
        evaluations[level] = {"rows": rows, "all_pass_if_signed": all(r["pass_if_signed"] for r in rows), "failed_metrics": [r["metric"] for r in rows if not r["pass_if_signed"]]}
    packet = {
        "schema_version": "polycrystal_w6_r2_uniaxial_gate_review_packet_v1",
        "gate_id": cfg["gate_id"],
        "official_status": "pending_R2_R3_signature_no_official_pass",
        "config": "configs/polycrystal_w6_uniaxial_gate_proposal.json",
        "config_sha256": sha(cfg_path),
        "evidence_sha256": sha(analysis_path),
        "provenance_warning": cfg["provenance_warning"],
        "W5_old_gate_not_applicable_without_review": "Old thresholds were fitted to fixed-lateral-contraction path; applying 0.25% global reaction threshold here would reject medium (1.118%). R2 must explicitly revise/supersede rather than silently switch.",
        "evaluations": evaluations,
        "medium_would_pass_all_if_signed": evaluations["medium"]["all_pass_if_signed"],
        "coarse_would_fail_metrics_if_signed": evaluations["coarse"]["failed_metrics"],
        "independent_RVE_context": "Between-RVE CV for global reaction 3.74%, mean Mises 3.36%, p99 1.90% exceeds medium-vs-fine differences; a mesh gate certifies discretization for a fixed RVE, not representativeness or generalization.",
        "R2_signature": cfg["R2_signature"],
    }
    (out / "r2_uniaxial_gate_review_packet.json").write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"official": packet["official_status"], "medium_pass": packet["medium_would_pass_all_if_signed"], "coarse_failed": packet["coarse_would_fail_if_signed"] if "coarse_would_fail_if_signed" in packet else packet["coarse_would_fail_metrics_if_signed"]}))


if __name__ == "__main__":
    main()

