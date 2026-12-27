"""Analyze W5 per-call UMAT local-newton instrumentation evidence."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w5"
    raw = out / "w5_iter_log.csv"
    compressed = out / "w5_iter_log.csv.gz"
    with raw.open("rb") as source, compressed.open("wb") as raw_target:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_target, mtime=0) as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
    frame = pd.read_csv(raw)
    expected_columns = ["call_id", "kstep", "kinc", "element", "integration_point", "local_iterations_sum", "iteration_segments", "pnewdt"]
    if list(frame.columns) != expected_columns:
        raise AssertionError("unexpected iteration log columns")
    if frame.isna().any().any():
        raise AssertionError("iteration log contains missing values")
    calls = frame["call_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(calls, np.arange(1, len(frame) + 1)):
        raise AssertionError("call_id is not contiguous from one")
    keys = frame[["element", "integration_point"]].drop_duplicates()
    expected_keys = {(e, p) for e in range(1, 1729) for p in range(1, 9)}
    if set(map(tuple, keys.to_numpy())) != expected_keys:
        raise AssertionError("log does not cover exactly 1728x8 element/IP keys")
    if not (frame["local_iterations_sum"] >= 0).all() or not (frame["iteration_segments"] >= 0).all():
        raise AssertionError("negative local work")
    if not ((frame["local_iterations_sum"] > 0) <= (frame["iteration_segments"] > 0)).all():
        raise AssertionError("iteration sum/segment inconsistency")
    key_calls = frame.groupby("kinc")["element"].size() / 13824
    if not np.allclose(key_calls, key_calls.round()):
        raise AssertionError("noninteger sweeps per key within an increment")
    by_increment = (
        frame.groupby("kinc")
        .agg(
            call_rows=("call_id", "size"),
            local_iterations=("local_iterations_sum", "sum"),
            positive_calls=("local_iterations_sum", lambda values: int((values > 0).sum())),
            zero_iteration_calls=("local_iterations_sum", lambda values: int((values == 0).sum())),
            max_call_iterations=("local_iterations_sum", "max"),
            mean_call_iterations=("local_iterations_sum", "mean"),
            max_segments=("iteration_segments", "max"),
        )
        .reset_index()
    )
    by_increment["sweeps_per_element_ip"] = by_increment["call_rows"] // 13824
    by_increment["mean_local_iterations_per_call"] = by_increment["local_iterations"] / by_increment["call_rows"]
    by_increment.to_csv(out / "w5_iter_log_by_increment.csv", index=False, lineterminator="\n")
    by_key = (
        frame.groupby(["element", "integration_point"])
        .agg(
            total_calls=("call_id", "size"),
            total_local_iterations=("local_iterations_sum", "sum"),
            positive_calls=("local_iterations_sum", lambda values: int((values > 0).sum())),
            zero_iteration_calls=("local_iterations_sum", lambda values: int((values == 0).sum())),
            max_call_iterations=("local_iterations_sum", "max"),
            mean_call_iterations=("local_iterations_sum", "mean"),
        )
        .reset_index()
    )
    by_key.to_csv(out / "w5_iter_log_by_key.csv", index=False, lineterminator="\n")
    offline = json.loads((out / "uniaxial_tension_odb.json").read_text(encoding="utf-8"))
    instrumented = json.loads((out / "uniaxial_tension_instrumented_odb.json").read_text(encoding="utf-8"))
    equivalence = {
        "mean_stress_components_exact_equal": offline["final_local"]["mean_cauchy_stress_components_MPa"] == instrumented["final_local"]["mean_cauchy_stress_components_MPa"],
        "mean_pointwise_mises_exact_equal": offline["final_local"]["mean_pointwise_mises_MPa"] == instrumented["final_local"]["mean_pointwise_mises_MPa"],
        "max_abs_sdv_exact_equal": offline["final_local"]["max_abs_sdv1_to_sdv12"] == instrumented["final_local"]["max_abs_sdv1_to_sdv12"],
        "entire_macro_U_history_exact_equal": offline["history"]["macro_reference_U"] == instrumented["history"]["macro_reference_U"],
        "entire_macro_RF_history_exact_equal": offline["history"]["macro_reference_RF_same_order"] == instrumented["history"]["macro_reference_RF_same_order"],
        "entire_mean_stress_history_exact_equal": offline["history"]["mean_cauchy_stress_components_MPa"] == instrumented["history"]["mean_cauchy_stress_components_MPa"],
        "accepted_frames": [offline["accepted_frames_including_initial"], instrumented["accepted_frames_including_initial"]],
    }
    if not all(value for key, value in equivalence.items() if key != "accepted_frames"):
        raise AssertionError("instrumented output differs from offline reference")
    summary = {
        "schema_version": "polycrystal_w5_local_iteration_log_analysis_v1",
        "status": "passed_real_plastic_run_with_per_call_log",
        "source_run": {
            "job": "w5ux",
            "input": "experiments/polycrystal_w5/uniaxial/W5_UNIAXIAL_TENSION_RVE030_C12.inp",
            "library": "local ignored instrumented derivative from temp_w5_instrumented/src",
            "environment_variable": "CP_W5_ITER_LOG",
            "compiler_returncode": 0,
            "solve_returncode": 0,
            "abaqus_completed_increments": 25,
            "cutbacks": 1,
            "errors": 0,
            "reported_cpu_s_with_logging": 42.0,
            "reported_wallclock_s_with_logging": 45.0,
            "offline_reference_cpu_s": 24.0,
            "offline_reference_wallclock_s": 27.0,
            "timing_note": "Instrumented run includes file flush per UMAT call; one run each, not an overhead benchmark.",
        },
        "log": {
            "columns": expected_columns,
            "rows_call_records": len(frame),
            "raw_csv_bytes": raw.stat().st_size,
            "raw_csv_sha256": sha256(raw),
            "gzip_path": "results/polycrystal_w5/w5_iter_log.csv.gz",
            "gzip_bytes": compressed.stat().st_size,
            "gzip_sha256": sha256(compressed),
            "call_ids_contiguous_unique": True,
            "kinc_min_max": [int(frame["kinc"].min()), int(frame["kinc"].max())],
            "unique_increment_values": int(frame["kinc"].nunique()),
            "unique_element_ip_keys": int(len(keys)),
            "expected_element_ip_keys": 13824,
            "all_negative_or_missing": False,
        },
        "work": {
            "total_local_newton_iterations_all_calls": int(frame["local_iterations_sum"].sum()),
            "positive_iteration_calls": int((frame["local_iterations_sum"] > 0).sum()),
            "zero_iteration_calls": int((frame["local_iterations_sum"] == 0).sum()),
            "mean_iterations_per_positive_call": float(frame.loc[frame["local_iterations_sum"] > 0, "local_iterations_sum"].mean()),
            "max_iterations_in_one_call": int(frame["local_iterations_sum"].max()),
            "calls_with_one_iteration_segment": int((frame["iteration_segments"] == 1).sum()),
            "calls_with_zero_segments": int((frame["iteration_segments"] == 0).sum()),
        },
        "per_key_aggregate": {
            "path": "results/polycrystal_w5/w5_iter_log_by_key.csv",
            "rows": int(len(by_key)),
            "total_calls_min_max_equal": [int(by_key["total_calls"].min()), int(by_key["total_calls"].max())],
            "total_local_iterations_min": int(by_key["total_local_iterations"].min()),
            "total_local_iterations_max": int(by_key["total_local_iterations"].max()),
            "total_local_iterations_mean": float(by_key["total_local_iterations"].mean()),
        },
        "per_increment_aggregate": {"path": "results/polycrystal_w5/w5_iter_log_by_increment.csv", "rows": int(len(by_increment)), "kinc_rows": by_increment.to_dict(orient="records")},
        "physical_equivalence_offline_vs_instrumented": equivalence,
        "semantics": {
            "local_iterations_sum": "sum of existing innerloop iteration counts returned to online_add_iter hooks within one UMAT call",
            "iteration_segments": "number of such contributions in the call",
            "pnewdt_recorded": "raw UMAT input value 1e36 in these logs; it did not encode cutback and is not used as acceptance status",
            "accepted_vs_trial": "Log captures every UMAT call, including calls during equilibrium updates/rejected trials. It is total attempted local work until Abaqus accepts the step; without an external attempt event tag, rows are not individually labelled accepted/rejected.",
            "traceability": "call_id plus kstep,kinc,element,integration_point identifies every logged invocation; per-increment and per-key aggregates are derived losslessly from raw CSV.",
        },
        "limits": "One coarse uniaxial tension run. Logging I/O inflates runtime and is intentionally enabled only by environment variable. No activation/gate label or wall-clock breakdown per sub-step yet.",
    }
    (out / "w5_iter_log_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = analyze(root)
    print(json.dumps({"rows": result["log"]["rows_call_records"], "total_iters": result["work"]["total_local_newton_iterations_all_calls"], "equivalence": result["physical_equivalence_offline_vs_instrumented"]}))

