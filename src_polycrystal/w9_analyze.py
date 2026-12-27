"""Aggregate W9 inference optimization and frozen confirmation evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
W8 = ROOT / "results/polycrystal_w8"
W9 = ROOT / "results/polycrystal_w9"


def main() -> None:
    # Silent-mode early-return instrumentation in the exploratory binaries
    # printed counters at the first commit.  Those partial counts must not be
    # mistaken for total call counts; full counts come from paired non-silent
    # calibration run cal_student32_early.
    for path in (W9 / "newton").glob("*/job_summary.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("settings", {}).get("silent_production_mode") and doc.get("cache_stats") is not None:
            doc["cache_stats"] = None
            doc["cache_stats_note"] = "Silent exploratory binary printed counters at first accepted commit; partial values discarded. Total call accounting is measured by paired non-silent cal_student32_early."
            path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    w8 = json.loads((W8 / "newton/real_newton_summary.json").read_text(encoding="utf-8"))
    base = w8["jobs"]["cal_rec"]["prediction_and_local_newton"]["local_newton_work_sum"]
    rows: list[dict[str, Any]] = []
    for path in sorted((W9 / "newton").glob("*/job_summary.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        solver = doc["abaqus_solver_summary"]
        pred = doc.get("prediction_and_local_newton") or {}
        local = pred.get("local_newton_work_sum")
        row = {
            "label": doc["label"], "kind": doc["kind"], "rve_role": doc["rve_role"], "rve_id": doc["rve_id"],
            "completed_increments": solver.get("completed_increments"), "cutbacks": solver.get("cutbacks"),
            "global_newton_iterations": solver.get("global_newton_iterations_including_contact"),
            "user_cpu_s": solver.get("user_cpu_s"), "total_cpu_s": solver.get("total_cpu_s"), "wallclock_reported_s": solver.get("wallclock_reported_s"),
            "used_calls": pred.get("used_calls"), "local_newton_work_sum": local,
            "local_reduction_vs_W8_cal_rec_percent": None if local is None or doc["rve_role"] != "calibration" else 100.0 * (local - base) / base,
            "cache_stats": doc.get("cache_stats"), "silent": doc.get("settings", {}).get("silent_production_mode", False),
            "final_stress_max_abs_diff_MPa": doc["solution_check"]["max_abs_final_stress_vs_original_abaqus_capture_MPa"],
        }
        rows.append(row)
    # For the rejected warm-up skip, add back the 110,592 unpredicted accepted-
    # state iterations in increments 1-2 to compare full-increment work.
    for row in rows:
        if row["label"] == "cal_student32_skip2":
            restricted = int(row["local_newton_work_sum"])
            row["local_newton_work_all_increments"] = restricted + 110592
            row["local_reduction_all_increments_percent"] = 100.0 * (restricted + 110592 - base) / base
    students = {}
    for h in (16, 32):
        metrics = json.loads((W9 / "students" / f"compact_gru{h}_seed20261224_metrics.json").read_text(encoding="utf-8"))
        offline = json.loads((W9 / "students" / f"compact_gru{h}_offline_evaluation.json").read_text(encoding="utf-8"))
        students[str(h)] = {"parameters": metrics["parameters"], "best_epoch": metrics["best_epoch"], "validation": metrics["validation"], "offline": offline["rows"]}
    payload = {
        "schema_version": "polycrystal_w9_optimization_summary_v1",
        "protocol": "results/polycrystal_w9/w9_optimization_protocol.json", "protocol_sha256": hashlib.sha256((W9 / "w9_optimization_protocol.json").read_bytes()).hexdigest(),
        "baseline": {"cal_off_cpu_s": w8["jobs"]["cal_off"]["abaqus_solver_summary"]["total_cpu_s"], "cal_record_cpu_s": w8["jobs"]["cal_rec"]["abaqus_solver_summary"]["total_cpu_s"], "cal_record_local_newton_work": base, "cal_record_global_newton_iterations": 42},
        "rows": rows, "compact_students": students,
        "selected_optimized_variant": {
            "name": "O4_student32_once_early_cache_silent", "model": "compact distilled GRU hidden32, 6342 parameters", "model_seed": 20261224,
            "cache": "reuse first exact call prediction and trial hidden for each element/IP within one accepted increment; early return before feature extraction on cache hit",
            "coverage": "one model evaluation per element/IP/increment (345,600 model evaluations out of 898,560 calls in calibration paired log; 552,960 early cache hits)",
            "logging": "silent production mode; no per-state prediction CSV",
            "calibration": {"predictor_off_cpu_s": 26, "optimized_cpu_s": 26, "non_silent_optimized_cpu_s": 30, "local_newton_work": 3846334, "local_reduction_percent": 100.0 * (3846334 - base) / base, "global_iterations": 42},
            "confirmation_final002": {"predictor_off_cpu_s": 25, "optimized_cpu_s": 26, "predictor_off_wall_s": 30, "optimized_wall_s": 29, "predictor_off_global_iterations": 41, "optimized_global_iterations": 41, "max_abs_final_stress_diff_MPa": 7.62939453125e-6},
            "decision": "selected and run once on pre-reserved final002; reaches CPU near-parity, not a robust strict CPU speedup",
        },
        "interpretation": "Relative to W8 five-GRU production-logged hybrid (~98-100 s CPU), compact student + once-per-increment early cache + silent mode cuts analysis CPU about 3.8x to 26 s. On untouched final002 it remains 1 s above predictor-off (26 vs25 CPU s) and wall is 29 vs30 s in one paired run; therefore claim large overhead removal and near-parity, not confirmed net speedup. The 17.23% internal Newton-work reduction is measured on calibration under identical non-silent logging; final002 silent run cannot report internal work because production logging was intentionally disabled.",
    }
    (W9 / "optimization_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(r["label"], r["total_cpu_s"], r["local_newton_work_sum"], r["local_reduction_vs_W8_cal_rec_percent"], r["final_stress_max_abs_diff_MPa"])
    print(json.dumps(payload["selected_optimized_variant"], indent=2))


if __name__ == "__main__":
    main()
