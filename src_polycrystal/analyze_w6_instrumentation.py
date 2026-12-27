"""Derive sweep acceptance tags, timing, and physical equivalence for W6 logger v2."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w6"
    raw = out / "w6_iter_log_v2.csv"
    events_path = out / "w6_accept_events.csv"
    compressed = out / "w6_iter_log_v2.csv.gz"
    with raw.open("rb") as src, compressed.open("wb") as raw_target:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_target, mtime=0) as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
    df = pd.read_csv(raw)
    events = pd.read_csv(events_path)
    expected_columns = ["call_id", "kstep", "kinc", "element", "integration_point", "local_iterations_sum", "iteration_segments", "wall_us", "gate_checked", "gate_active", "prediction_used", "pnewdt"]
    if list(df.columns) != expected_columns or df.isna().any().any():
        raise AssertionError("v2 log schema or missing values invalid")
    if not np.array_equal(df.call_id.to_numpy(), np.arange(1, len(df) + 1)):
        raise AssertionError("v2 call_id not contiguous")
    sweep_size = 1728 * 8
    if len(df) % sweep_size:
        raise AssertionError("log is not an integer number of complete 1728x8 sweeps")
    sweeps = len(df) // sweep_size
    df["sweep_id"] = (df.call_id.to_numpy() - 1) // sweep_size + 1
    # Validate each sweep covers every element/IP exactly once and stays on one kinc.
    for sweep_id in range(1, sweeps + 1):
        block = df.iloc[(sweep_id - 1) * sweep_size : sweep_id * sweep_size]
        if block["kinc"].nunique() != 1:
            raise AssertionError(f"sweep {sweep_id} mixes increments")
        if len(block.drop_duplicates(["element", "integration_point"])) != sweep_size:
            raise AssertionError(f"sweep {sweep_id} has duplicate element/IP")
        if int(block.element.iloc[0]) != 1 or int(block.element.iloc[-1]) != 1728:
            raise AssertionError(f"sweep {sweep_id} order unexpected")
    event_kinc = [int(v) for v in events.loc[events.event == "ACCEPT_INCREMENT", "kinc"]]
    if event_kinc != list(range(1, 26)) or len(events) != 25:
        raise AssertionError("accepted increment events incomplete")
    sweep_meta = df.groupby("sweep_id").agg(kinc=("kinc", "first"), local_iterations=("local_iterations_sum", "sum"), wall_us=("wall_us", "sum"), start_call=("call_id", "min"), end_call=("call_id", "max")).reset_index()
    accepted_sweep_for_kinc = sweep_meta.groupby("kinc")["sweep_id"].max().to_dict()
    sweep_meta["accepted_event_seen_for_kinc"] = sweep_meta["kinc"].isin(event_kinc)
    sweep_meta["sweep_tag"] = [("accepted_final_sweep" if sid == accepted_sweep_for_kinc[int(k)] else "nonfinal_or_rejected_trial_sweep") for sid, k in zip(sweep_meta.sweep_id, sweep_meta.kinc)]
    map_tag = sweep_meta.set_index("sweep_id")["sweep_tag"].to_dict()
    df["sweep_tag"] = df["sweep_id"].map(map_tag)
    by_status = df.groupby("sweep_tag").agg(calls=("call_id", "size"), local_iterations=("local_iterations_sum", "sum"), wall_us=("wall_us", "sum"), positive_calls=("local_iterations_sum", lambda x: int((x > 0).sum()))).reset_index()
    accepted = df[df.sweep_tag == "accepted_final_sweep"]
    nonfinal = df[df.sweep_tag == "nonfinal_or_rejected_trial_sweep"]
    # Per-increment status table and save.
    per_increment = df.groupby(["kinc", "sweep_id", "sweep_tag"]).agg(calls=("call_id", "size"), local_iterations=("local_iterations_sum", "sum"), wall_us=("wall_us", "sum"), max_call_iterations=("local_iterations_sum", "max"), positive_calls=("local_iterations_sum", lambda x: int((x > 0).sum()))).reset_index()
    per_increment.to_csv(out / "w6_iter_by_increment_status.csv", index=False, lineterminator="\n")
    # Physical equivalence against offline W5 and v2 run.
    offline = json.loads((root / "results" / "polycrystal_w5" / "uniaxial_tension_odb.json").read_text(encoding="utf-8"))
    v2 = json.loads((out / "uniaxial_tension_v2_odb.json").read_text(encoding="utf-8"))
    equivalence = {
        "mean_stress_components_exact_equal": offline["final_local"]["mean_cauchy_stress_components_MPa"] == v2["final_local"]["mean_cauchy_stress_components_MPa"],
        "mean_mises_exact_equal": offline["final_local"]["mean_pointwise_mises_MPa"] == v2["final_local"]["mean_pointwise_mises_MPa"],
        "max_sdv_exact_equal": offline["final_local"]["max_abs_sdv1_to_sdv12"] == v2["final_local"]["max_abs_sdv1_to_sdv12"],
        "macro_U_history_exact_equal": offline["history"]["macro_reference_U"] == v2["history"]["macro_reference_U"],
        "macro_RF_history_exact_equal": offline["history"]["macro_reference_RF_same_order"] == v2["history"]["macro_reference_RF_same_order"],
        "mean_stress_history_exact_equal": offline["history"]["mean_cauchy_stress_components_MPa"] == v2["history"]["mean_cauchy_stress_components_MPa"],
    }
    if not all(equivalence.values()):
        raise AssertionError("v2 instrumentation changed physical results")
    wall = df.wall_us.to_numpy()
    positive_wall = wall[wall > 0]
    summary = {
        "schema_version": "polycrystal_w6_instrumentation_analysis_v2",
        "status": "passed_instrumented_v2_run_with_accepted_event_markers_and_per_call_timing",
        "log": {
            "columns": expected_columns,
            "rows": len(df),
            "raw_bytes": raw.stat().st_size,
            "raw_sha256": sha(raw),
            "gzip_path": "results/polycrystal_w6/w6_iter_log_v2.csv.gz",
            "gzip_bytes": compressed.stat().st_size,
            "gzip_sha256": sha(compressed),
            "sweeps": sweeps,
            "sweep_size": sweep_size,
            "calls_per_key": sweeps,
        },
        "accepted_event_tokens": {
            "event_file": "results/polycrystal_w6/w6_accept_events.csv",
            "accepted_events": len(events),
            "kinc_range": [min(event_kinc), max(event_kinc)],
            "semantics": "UEXTERNALDB LOP=2 writes ACCEPT_INCREMENT. For each kinc, the last complete ordered UMAT sweep before its accept marker is tagged accepted_final_sweep; earlier complete sweeps are nonfinal_or_rejected_trial_sweep. This is a deterministic postprocessing convention, not an Abaqus native per-call accept bit.",
            "sweeps_by_tag": {tag: int((sweep_meta.sweep_tag == tag).sum()) for tag in ("accepted_final_sweep", "nonfinal_or_rejected_trial_sweep")},
        },
        "work_by_tag": by_status.to_dict(orient="records"),
        "total": {
            "local_iterations": int(df.local_iterations_sum.sum()),
            "accepted_final_sweep_calls": int(len(accepted)),
            "accepted_final_sweep_iterations": int(accepted.local_iterations_sum.sum()),
            "nonfinal_or_rejected_trial_calls": int(len(nonfinal)),
            "nonfinal_or_rejected_trial_iterations": int(nonfinal.local_iterations_sum.sum()),
            "positive_iteration_calls": int((df.local_iterations_sum > 0).sum()),
            "zero_iteration_calls": int((df.local_iterations_sum == 0).sum()),
        },
        "timing": {
            "clock": "Fortran system_clock per call; Windows observed tick resolution about 1000 microseconds",
            "sum_wall_us": int(wall.sum()),
            "nonzero_calls": int(len(positive_wall)),
            "zero_resolution_calls": int((wall == 0).sum()),
            "nonzero_min_max_us": [int(positive_wall.min()), int(positive_wall.max())],
        },
        "gates": {
            "gate_checked_calls": int(df.gate_checked.sum()),
            "gate_active_calls": int(df.gate_active.sum()),
            "prediction_used_calls": int(df.prediction_used.sum()),
            "status": "columns and w6_iter_gate hook exist; this offline constitutive run has no neural predictor attached, so all remain zero. No real neural activation claim.",
        },
        "instrumented_run": {"job": "w6ux", "completed_increments": 25, "cutbacks": 1, "errors": 0, "cpu_s": 44.0, "wall_s": 48.0, "offline_reference_cpu_s": 24.0, "offline_reference_wall_s": 27.0},
        "physical_equivalence_offline_vs_v2": equivalence,
        "sweep_table": sweep_meta.to_dict(orient="records"),
        "per_increment_status_table": "results/polycrystal_w6/w6_iter_by_increment_status.csv",
    }
    (out / "w6_instrumentation_analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = analyze(root)
    print(json.dumps({"rows": result["log"]["rows"], "sweeps": result["log"]["sweeps"], "total": result["total"], "timing": result["timing"], "equivalence": result["physical_equivalence_offline_vs_v2"]}))

