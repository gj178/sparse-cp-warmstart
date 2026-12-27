"""D03: freeze the independent polycrystal split before generating outcomes.

The 60-slot reservation from M06 is retained.  Three pre-reserved *train*
slots are promoted, before any outcome is generated, into two fitting RVEs and
one early-stopping validation RVE.  The active W8 pilot uses one additional
calibration RVE and one untouched final RVE.  Whole RVEs are the independent
units; integration points and increments are repeated measurements inside an
RVE and are never treated as independent replicates.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ACTIVE = {
    "PC-RVE-TRAIN-A-001": ("train", "fit"),
    "PC-RVE-TRAIN-A-002": ("train", "fit"),
    "PC-RVE-TRAIN-A-003": ("validation", "early_stopping"),
    "PC-RVE-CALIBRATION-A-001": ("calibration", "gate_calibration"),
    "PC-RVE-FINAL-A-001": ("final", "untouched_final_evaluation"),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze(root: Path) -> dict[str, Any]:
    m06_path = root / "results" / "polycrystal_w6" / "m06_candidate_pool_manifest.json"
    m06 = json.loads(m06_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for source in m06["records"]:
        row = dict(source)
        rve_id = str(row["rve_id"])
        pool_role = str(row["pool_role"])
        # A validation RVE may only come from the pre-reserved train pool.  It
        # must never be promoted from calibration or final, and no observed
        # development RVE can leak into fitting.
        if rve_id in ACTIVE:
            role, purpose = ACTIVE[rve_id]
            if role == "validation":
                if pool_role != "train":
                    raise AssertionError("validation promotion must come from reserved train slots")
            elif role != pool_role:
                raise AssertionError(f"role mutation outside train->validation: {rve_id}")
            active = True
        else:
            role, purpose = pool_role, "reserved_not_activated_in_w8_pilot"
            active = False
        row.update(
            {
                "d03_role": role,
                "d03_purpose": purpose,
                "active_in_w8_pilot": active,
                "data_generated": False,
                "final_split_frozen": True,
            }
        )
        rows.append(row)

    active_rows = [row for row in rows if row["active_in_w8_pilot"]]
    if len(active_rows) != 5 or len({row["rve_id"] for row in active_rows}) != 5:
        raise AssertionError("active split is not five distinct RVEs")
    all_ids = [row["rve_id"] for row in rows]
    active_ids = [row["rve_id"] for row in active_rows]
    active_seeds = [row[k] for row in active_rows for k in ("morphology_seed", "orientation_seed")]
    if len(set(all_ids)) != 60 or len(set(active_seeds)) != 10 or set(active_ids) & {"DEV-R0-UNIAXIAL"}:
        raise AssertionError("RVE or seed leakage in frozen split")
    payload: dict[str, Any] = {
        "schema_version": "polycrystal_w8_d03_frozen_split_v1",
        "freeze_id": "PC-W8-D03-UNIAXIAL-PILOT-V1",
        "status": "frozen_before_active_w8_outcomes",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_m06": {
            "path": str(m06_path.relative_to(root)).replace("\\", "/"),
            "sha256": sha(m06_path),
            "total_reserved_slots": len(rows),
        },
        "independent_unit": "whole RVE",
        "protocol": {
            "path_id": "W5_UNIAXIAL_TENSION",
            "config": "configs/polycrystal_w5_uniaxial_periodic.json",
            "mesh": "30 grains; periodic Voronoi voxels; 12x12x12 C3D8; 1728 elements; 8 IP/element",
            "loading": "accepted UMAT increments from macro-stress-free uniaxial periodic tension Hxx=0.02t",
            "path_count": 1,
        },
        "active_counts": {"train": 2, "validation": 1, "calibration": 1, "final": 1},
        "activated_rve_ids": active_ids,
        "leakage_audit": {
            "all_60_rve_ids_unique": True,
            "active_10_seeds_unique": True,
            "rve_disjoint_across_roles": True,
            "development_rve_used_for_fit_or_selection": False,
            "outcomes_seen_before_freeze": False,
            "normalizer_fit_roles": ["train"],
            "early_stopping_roles": ["validation"],
            "gate_selection_roles": ["calibration"],
            "reporting_roles": ["final"],
        },
        "scope_and_limits": [
            "All 60 M06 slots are frozen; only five fresh A-texture RVEs are activated in this W8 compute cohort.",
            "The cohort is a one-path engineering pilot, not a multi-RVE confirmatory power study.",
            "RVEs, elements, IPs, increments and UMAT calls within one RVE are repeated measurements, not independent replicates.",
            "Calibration and final RVEs are not loaded by fitting or early stopping.",
        ],
        "records": rows,
    }
    out = root / "results" / "polycrystal_w8"
    out.mkdir(parents=True, exist_ok=True)
    (out / "d03_frozen_split.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = freeze(root)
    print(json.dumps({"freeze_id": result["freeze_id"], "active": result["activated_rve_ids"]}))
