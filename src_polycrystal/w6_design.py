"""W6 R3 pilot variance design and concrete nonoverlapping candidate RVE pools."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t


def r3_design(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w6"
    files = {
        "R0": root / "results" / "polycrystal_w5" / "uniaxial_tension_odb.json",
        "I1": out / "uniaxial_ind_i1_odb.json",
        "I2": out / "uniaxial_ind_i2_odb.json",
        "I3": out / "uniaxial_ind_i3_odb.json",
    }
    rows = []
    for rve_id, path in files.items():
        d = json.loads(path.read_text(encoding="utf-8"))
        local = d["final_local"]
        pct = local["percentiles_pointwise_mises_MPa"]
        rows.append(
            {
                "rve_id": rve_id,
                "generalized_axial_reaction": d["final_macro_reference_reactions"]["X1"],
                "mean_S11_MPa": local["mean_cauchy_stress_components_MPa"][0],
                "mean_mises_MPa": local["mean_pointwise_mises_MPa"],
                "p95_mises_MPa": pct["p95"],
                "p99_mises_MPa": pct["p99"],
                "mean_abs_sdv": local["mean_abs_sdv1_to_sdv12"],
            }
        )
    metrics = ["generalized_axial_reaction", "mean_S11_MPa", "mean_mises_MPa", "p95_mises_MPa", "p99_mises_MPa", "mean_abs_sdv"]
    summary = {}
    for metric in metrics:
        values = np.asarray([row[metric] for row in rows], dtype=float)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        cv = sd / abs(mean)
        sample_sizes = {}
        for label, half_width in (("relative_halfwidth_5pct", 0.05), ("relative_halfwidth_3pct", 0.03), ("relative_halfwidth_2pct", 0.02), ("relative_halfwidth_1p5pct", 0.015)):
            n = 4
            for _ in range(100):
                critical = float(student_t.ppf(0.975, max(1, n - 1)))
                updated = max(3, int(math.ceil((critical * cv / half_width) ** 2)))
                if updated == n:
                    break
                n = updated
            sample_sizes[label] = {"target_relative_halfwidth": half_width, "normal_t_approx_n_per_stratum": n}
        summary[metric] = {
            "values": values.tolist(),
            "mean": mean,
            "sample_sd_ddof1": sd,
            "pilot_cv": cv,
            "min_max_range_percent_of_mean": float(100.0 * (values.max() - values.min()) / abs(mean)),
            "sample_size_estimates": sample_sizes,
        }
    # Provisional design rule: pilot CV is itself uncertain with only four
    # implementations. Choose at least eight independent RVEs per final
    # stratum to tolerate underestimation while not claiming power for a
    # treatment contrast that does not exist yet.
    design = {
        "schema_version": "polycrystal_w6_r3_pilot_design_v1",
        "study_id": "PC-W6-R3-MULTI-RVE-DESIGN-V1",
        "status": "pilot_variance_and_proposal_pending_R3_signature",
        "independent_unit": "whole RVE",
        "nested_levels_explicitly_not_independent": ["UMAT calls", "increments", "integration points", "elements", "grains", "paths repeated inside the same RVE without a separate RVE block"],
        "pilot": {"n_independent_rves": 4, "rows": rows, "condition": "N=12 coarse, 30 grains, uniaxial macro-stress tension Hxx=.02, offline Oxford id11", "variance_uncertainty": "4 independent RVE give only 3 degrees of freedom; CV confidence is wide"},
        "metric_pilot_statistics": summary,
        "provisional_design_proposal": {
            "minimum_independent_rves_per_final_grain_texture_path_stratum": 10,
            "rationale": "Pilot between-RVE CV is about 1.9-3.7% for the listed metrics. A t-approximation gives up to 9 independent RVE for a 3% relative half-width of the axial stress/reaction; 10 is rounded upward to tolerate CV underestimation from only four implementations. Extreme/tail metrics still require intervals and leave-one-RVE-out sensitivity.",
            "final_paired_power": "not computable yet: requires paired method differences from development runs; D07/W12 remains the formal power analysis",
            "recommended_analysis": ["one row per independent RVE or RVE x path block", "t or bootstrap CI across whole RVE", "leave-one-RVE-out sensitivity", "separate texture/grain-count strata", "never treat 13,824 IP or 857,088 calls as sample size"],
        },
        "R3_signature": {"reviewer": None, "decision": "pending", "date": None},
        "non_claims": ["10 is a provisional engineering planning number, not a signed final power result", "Variance on other paths/grain counts/textures may differ", "This pilot uses one coarse mesh only"],
    }
    (out / "r3_pilot_variance_design.json").write_text(json.dumps(design, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return design


def m06_pools(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w6"
    reservations = json.loads((root / "results" / "polycrystal_w45" / "m06_pool_seed_reservations.json").read_text(encoding="utf-8"))
    # Candidate pool sizes align with the provisional minimum 10 final blocks.
    # These remain pre-data candidates; D03/W8 freezes the hierarchy.
    selected_per_role = {"development": 2, "train": 8, "calibration": 10, "final": 10}
    records = []
    for role, count in selected_per_role.items():
        for texture in reservations["texture_candidates"]:
            chosen = [r for r in reservations["records"] if r["split_role"] == role and r["texture_candidate"] == texture][:count]
            if len(chosen) != count:
                raise AssertionError("reserved pool capacity insufficient")
            for item in chosen:
                records.append(
                    {
                        "rve_id": item["rve_id"],
                        "pool_role": role,
                        "texture_candidate": texture,
                        "slot": item["slot"],
                        "morphology_seed": item["morphology_seed"],
                        "orientation_seed": item["orientation_seed"],
                        "selected_in_candidate_pool": True,
                        "data_generated": False,
                        "final_split_frozen": False,
                    }
                )
    ids = [r["rve_id"] for r in records]
    seeds = [r["morphology_seed"] for r in records] + [r["orientation_seed"] for r in records]
    if len(records) != 60 or len(set(ids)) != 60 or len(set(seeds)) != 120:
        raise AssertionError("M06 candidate pools overlap or have duplicate seeds")
    role_counts = {role: sum(1 for r in records if r["pool_role"] == role) for role in selected_per_role}
    manifest = {
        "schema_version": "polycrystal_m06_candidate_pool_manifest_v1",
        "status": "w6_candidate_pools_from_reservations_pending_D03_freeze_and_R3_review",
        "provenance": "results/polycrystal_w45/m06_pool_seed_reservations.json",
        "candidate_counts": role_counts,
        "texture_candidates": reservations["texture_candidates"],
        "total_candidate_rves": len(records),
        "leakage_audit": {"unique_rve_ids": True, "unique_120_seeds": True, "same_rve_in_multiple_roles": False, "data_generated_for_these_pool_slots": False},
        "note": "Candidate role assignments only. No trajectory/data exists for these slots; D03/W8 may select a subset or freeze hierarchy before outcomes. M06 reservation IDs are not statistical observations.",
        "records": records,
    }
    (out / "m06_candidate_pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (out / "m06_candidate_pool_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    design = r3_design(root)
    pools = m06_pools(root)
    print(json.dumps({"r3_status": design["status"], "candidate_rves": pools["total_candidate_rves"]}))

