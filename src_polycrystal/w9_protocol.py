"""Freeze the W9 optimization/confirmation protocol before new RVE outcomes."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    d03 = json.loads((ROOT / "results/polycrystal_w8/d03_frozen_split.json").read_text(encoding="utf-8"))
    reserved = next(r for r in d03["records"] if r["rve_id"] == "PC-RVE-FINAL-A-002")
    if reserved["d03_role"] != "final" or reserved["active_in_w8_pilot"]:
        raise AssertionError("W9 confirmation RVE must be a reserved, previously inactive final RVE")
    out = ROOT / "results/polycrystal_w9"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "polycrystal_w9_optimization_protocol_v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_final_A002_data_generation",
        "round": "W9 inference-cost optimization after W8 real Newton result",
        "evidence_used_before_freeze": [
            "W8 calibration/final001 real Newton showed poly-GRU local work reduction but high CPU inference cost",
            "W8 sparse pointwise MLP was inaccurate and increased local Newton work",
        ],
        "frozen_roles": {
            "fit": ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"],
            "validation_and_selection": "PC-RVE-TRAIN-A-003",
            "calibration_and_real_newton_tuning": "PC-RVE-CALIBRATION-A-001",
            "retrospective_optimization_development": "PC-RVE-FINAL-A-001 (already opened in W8, never again called untouched)",
            "untouched_confirmation": reserved["rve_id"],
        },
        "new_confirmation_rve": {
            "rve_id": reserved["rve_id"], "morphology_seed": reserved["morphology_seed"], "orientation_seed": reserved["orientation_seed"],
            "reserved_d03_role": reserved["d03_role"], "data_generated_before_protocol": False,
        },
        "source_lineage": {"d03_sha256": sha(ROOT / "results/polycrystal_w8/d03_frozen_split.json"), "m06_sha256": sha(ROOT / "results/polycrystal_w6/m06_candidate_pool_manifest.json")},
        "candidate_order": [
            {"id": "O1_single_gru", "idea": "one poly-trained GRU instead of five; choose lowest validation RMSE seed before looking at final Newton effect"},
            {"id": "O2_repeat_cache", "idea": "within each element/IP/increment reuse exact prediction+GRU trial state when normalized 30-input vector repeats; cache never crosses committed increments"},
            {"id": "O3_skip_warmup", "idea": "skip predictor on first two increments where calibration accepted-state inner work reduction was exactly zero; retain only if real calibration shows no lost local saving"},
            {"id": "O4_compact_student_or_early_gate", "idea": "only if O1-O3 cannot approach CPU-off baseline; tune on calibration, validation-disjoint"},
        ],
        "decision_metrics": {
            "primary": "Abaqus analysis total CPU seconds versus predictor-off same RVE",
            "safety": ["25 increments complete", "global Newton iterations and cutbacks nonincreasing versus predictor-off", "final stress agreement with original Abaqus capture"],
            "mechanism": ["inner local Newton work sum from Fortran UMAT calls", "model inference/cache/coverage counters"],
            "success_rule": "A chosen optimized hybrid has lower analysis CPU than predictor-off with unchanged convergence and no material accuracy degradation; otherwise report no net benefit.",
        },
        "final_A002_policy": "Original cold capture is generated before optimization jobs for truth establishment only. No model, threshold, alpha, cache rule or code variant may be changed after any optimized A002 solve; only the calibration-chosen variant is run once there.",
        "scope_limit": "Same one-path 30-grain uniaxial tension engineering pilot; no universal speed or multi-path claim.",
    }
    path = out / "w9_optimization_protocol.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"protocol": str(path.relative_to(ROOT)), "confirm_rve": reserved["rve_id"], "sha256": sha(path)}))


if __name__ == "__main__":
    main()
