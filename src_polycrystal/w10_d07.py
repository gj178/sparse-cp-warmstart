"""D07 pilot power/variance planning for whole-RVE paired endpoints."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
W6 = ROOT / "results/polycrystal_w6"
W8 = ROOT / "results/polycrystal_w8"
W9 = ROOT / "results/polycrystal_w9"
W10 = ROOT / "results/polycrystal_w10"


def main() -> None:
    w8 = json.loads((W8 / "newton/real_newton_summary.json").read_text(encoding="utf-8"))["jobs"]
    pairs = []
    for role, base_label, method_label, method in [
        ("calibration_W5_RVE", "cal_rec", "cal_gru_u", "five_GRU64_unconditional"),
        ("final001_W5_RVE", "final_rec", "final_gru_u", "five_GRU64_unconditional"),
    ]:
        base = w8[base_label]["prediction_and_local_newton"]["local_newton_work_sum"]
        method_work = w8[method_label]["prediction_and_local_newton"]["local_newton_work_sum"]
        pairs.append({"rve": role, "method": method, "cold_five_logged_work": base, "hybrid_work": method_work, "paired_difference": method_work - base, "relative_change": (method_work - base) / base})
    s06 = json.loads((W10 / "s06/s06_serial_c1/run_summary.json").read_text(encoding="utf-8")) if (W10 / "s06/s06_serial_c1/run_summary.json").is_file() else None
    if s06:
        base = w8["cal_rec"]["prediction_and_local_newton"]["local_newton_work_sum"]
        method = s06["fixed_counter_lines"][0]["accepted_local_newton_work"]
        pairs.append({"rve": "calibration_W9_GRU32", "method": "compact_GRU32_once_cache_silent", "cold_five_logged_work": base, "hybrid_work": method, "paired_difference": method - base, "relative_change": (method - base) / base})
    # Only the two same-method five-GRU pairs estimate between-RVE variance.
    same = [p for p in pairs if p["method"] == "five_GRU64_unconditional"]
    diffs = [p["paired_difference"] for p in same]
    mean_diff = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((x - mean_diff) ** 2 for x in diffs) / (len(diffs) - 1))
    # Conservative planning minimum carried from W6 R3: 10 independent whole
    # RVEs per final grain/texture/path stratum.  The same ten RVE blocks can
    # carry four fixed path conditions; paths are paired conditions, not extra
    # independent RVE replicates.
    target_n = 10
    df = target_n - 1
    tcrit = float(student_t.ppf(0.975, df))
    pilot_cv_diff = sd / abs(mean_diff)
    projected_halfwidth = tcrit * sd / math.sqrt(target_n)
    r3 = json.loads((W6 / "r3_pilot_variance_design.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "polycrystal_w10_d07_power_plan_v1",
        "status": "pilot_variance_and_proposed_final_replication_pending_R3",
        "independent_unit": "whole RVE; four paths are paired fixed conditions within an RVE, model seeds are nested",
        "paired_local_newton_pilot": pairs,
        "same_method_two_RVE_pilot": {
            "pairs": same, "mean_difference": mean_diff, "sd_difference_ddof1": sd, "cv_of_difference": pilot_cv_diff,
            "warning": "Only two independent RVE implementations and one method; SD and CV are highly uncertain and are not a confirmatory variance estimate.",
        },
        "conservative_planning_target": {
            "independent_rves_per_final_texture_path_stratum": target_n,
            "basis": "Carry W6 provisional minimum 10 to tolerate pilot CV underestimation; do not reduce n merely because two RVE local-work differences look similar.",
            "same_ten_RVE_blocks": "Use the same ten independent RVEs for all four fixed path conditions with paired within-RVE path contrasts; do not count 10x4 path blocks as 40 independent RVE draws.",
            "projected_paired_difference_ci95_halfwidth_using_pilot_sd": projected_halfwidth,
            "warnings": ["projection assumes SD from two RVEs is applicable", "it addresses local Newton mechanism only, not CPU/wall engineering endpoint"],
        },
        "engineering_endpoint": {
            "observed_W9_final002": {"off_cpu_s": 25, "optimized_cpu_s": 26, "difference_cpu_s": 1, "off_wall_s": 30, "optimized_wall_s": 29, "difference_wall_s": -1},
            "power_status": "not estimable as a positive effect: observed CPU effect is near zero/slightly adverse and only one paired RVE; must never select n from a favourable single wall-time difference.",
            "planned_measurement": "After S06, alternate repeated off/optimized pairs within each final RVE, report paired mean difference and 95% CI across whole RVE; analysis CPU primary engineering endpoint, wall time co-primary only on frozen production mesh/hardware.",
        },
        "final_pool_gap": {
            "M06_final_A_uniform_total": 10, "already_opened_not_confirmatory": ["PC-RVE-FINAL-A-001", "PC-RVE-FINAL-A-002"],
            "remaining_unopened_A_uniform": 8, "required_if_target10": 10, "additional_preoutcome_A_uniform_RVEs_needed": 2,
            "action": "Register and R3-sign at least two fresh A-uniform final RVE seeds before any of their outcomes; do not recycle A001/A002. Texture B remains out of confirmatory scope unless trained and separately powered.",
        },
        "W6_implementation_variance_reference": {k: {"pilot_cv": v["pilot_cv"], "n_for_3pct_relative_halfwidth": v["sample_size_estimates"]["relative_halfwidth_3pct"]["normal_t_approx_n_per_stratum"]} for k, v in r3["metric_pilot_statistics"].items()},
        "R3_decision": {"reviewer": None, "decision": "pending", "date": None},
    }
    out = W10 / "d07_power_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"paired_pilot": pairs, "target_n": target_n, "remaining_gap": 2, "engineering_power": report["engineering_endpoint"]["power_status"]}))


if __name__ == "__main__":
    main()
