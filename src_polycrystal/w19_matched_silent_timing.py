"""Post-W18 matched silent timing for the actual W16 path experts.

The W16 "optimized" timing imported the W9/W10 distilled model.  This module
keeps that historical evidence intact and reruns a counterbalanced silent
comparison with the exported validation-best W16 path-expert assets.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .w8_newton_eval import parse_msg
from .w8_poly_capture import E, NIP, _abq, sha
from .w9_inference import TEMPLATE
from .w10_s06 import production_source, patch_solver_sources

ROOT = Path(__file__).resolve().parents[1]
W19 = ROOT / "results/polycrystal_w19"
WORK = ROOT / "temp_polycrystal_w19"
PATHS: dict[str, dict[str, Any]] = {
    "tension": {
        "assets": "results/polycrystal_w16/assets/tension_best",
        "input": "experiments/polycrystal_w8/loaded_inputs/PC-RVE-CALIBRATION-A-001__W5_UNIAXIAL_TENSION.inp",
        "h5": "data_polycrystal_w8/calibration/PC-RVE-CALIBRATION-A-001-UNIAXIAL-accepted-v1.h5",
        "tid": "PC-RVE-CALIBRATION-A-001",
        "expected_local_work": 4184317,
    },
    "compression": {
        "assets": "results/polycrystal_w16/assets/compression_best",
        "input": "experiments/polycrystal_w12/d09/inputs/PC-RVE-CALIBRATION-A-001__compression.inp",
        "h5": "data_polycrystal_w12/multipath/PC-RVE-CALIBRATION-A-001__compression-accepted-v1.h5",
        "tid": "PC-RVE-CALIBRATION-A-001__compression",
        "expected_local_work": 4191290,
    },
    "shear": {
        "assets": "results/polycrystal_w16/assets/shear_best",
        "input": "experiments/polycrystal_w12/d09/inputs/PC-RVE-CALIBRATION-A-001__shear.inp",
        "h5": "data_polycrystal_w12/multipath/PC-RVE-CALIBRATION-A-001__shear-accepted-v1.h5",
        "tid": "PC-RVE-CALIBRATION-A-001__shear",
        "expected_local_work": 3511099,
    },
}


def build_source(work: Path) -> tuple[Path, Path]:
    """Build the same production-safe indexed source used by W10 S06."""
    src, tmp = work / "src", work / "tmp"
    if work.exists():
        shutil.rmtree(work)
    src.mkdir(parents=True)
    tmp.mkdir(parents=True)
    for item in TEMPLATE.glob("*.f"):
        shutil.copy2(item, src / item.name)
    original = (TEMPLATE / "online_predict.f").read_text(encoding="ascii")
    (src / "online_predict.f").write_text(
        production_source(original), encoding="ascii", newline="\n"
    )
    patch_solver_sources(src)
    return src, tmp


def extract_final_stress(
    odb: Path, h5_path: Path, trajectory_id: str, evidence: Path
) -> dict[str, Any]:
    csv_path = evidence / "final_stress_ip.csv"
    proc = subprocess.run(
        [
            _abq(),
            "python",
            str(ROOT / "src_polycrystal/extract_w8_final_stress.py"),
            "--odb",
            str(odb),
            "--out",
            str(csv_path),
        ],
        cwd=evidence,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not csv_path.is_file():
        raise RuntimeError(f"final-stress extraction failed: {proc.stderr[-1000:]}")
    stress = (
        pd.read_csv(csv_path)
        .sort_values(["element", "ip"])[["s1", "s2", "s3", "s4", "s5", "s6"]]
        .to_numpy(float)
        .reshape(E, NIP, 6)
    )
    with h5py.File(h5_path, "r") as handle:
        truth = handle["trajectories"][trajectory_id]["truth_stress_global"][
            -1
        ].astype(float)
    delta = stress - truth
    with csv_path.open("rb") as source, gzip.open(
        evidence / "final_stress_ip.csv.gz", "wb", compresslevel=6
    ) as target:
        shutil.copyfileobj(source, target)
    csv_path.unlink()
    return {
        "max_abs_final_stress_vs_original_capture_MPa": float(np.max(np.abs(delta))),
        "rmse_final_MPa": float(np.sqrt(np.mean(delta * delta))),
        "within_1e_5_MPa": bool(np.max(np.abs(delta)) <= 1e-5),
    }


def run_on(path_key: str, pair: int) -> dict[str, Any]:
    cfg = PATHS[path_key]
    label = f"w19_{path_key}_on_p{pair:02d}"
    work = WORK / label
    src, tmp = build_source(work)
    shutil.copy2(ROOT / cfg["input"], src / "job.inp")
    evidence = W19 / "runs" / label
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    assets = ROOT / cfg["assets"]
    env = os.environ.copy()
    env.update(
        {
            "TMP": str(tmp),
            "TEMP": str(tmp),
            "TMPDIR": str(tmp),
            "CP_ASSET_DIR": str(assets),
            "CP_PREDICT_MODE": "hybrid",
            "CP_PREDICT_LOG": str(evidence / "unused.csv"),
            "CP_PREDICT_ALPHA": "1.0",
            "CP_PREDICT_MIN_KINC": "1",
            "CP_CACHE_STALE_MODE": "1",
            "CP_PREDICT_SILENT": "1",
        }
    )
    started = time.time()
    with (evidence / "console.log").open("wb") as log:
        result = subprocess.run(
            [
                _abq(),
                f"job={label}",
                "input=job.inp",
                "user=onlineU.f",
                "cpus=1",
                "interactive",
            ],
            cwd=src,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.time() - started
    msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if (
        result.returncode != 0
        or not sta.is_file()
        or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace")
    ):
        raise RuntimeError(f"matched silent W16 run failed: {label}")
    shutil.copy2(msg, evidence / "analysis.msg")
    shutil.copy2(sta, evidence / "analysis.sta")
    console = (evidence / "console.log").read_text(errors="replace")
    lines = re.findall(
        r"ONLINE_FIXED_FINAL\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", console
    )
    if len(lines) != 1:
        raise RuntimeError(f"{label}: expected one final counter line, got {len(lines)}")
    states, work_count, hits, misses, calls = map(int, lines[0])
    counters = {
        "accepted_states": states,
        "accepted_local_newton_work": work_count,
        "cache_hits": hits,
        "cache_misses": misses,
        "predictor_calls": calls,
    }
    if work_count != cfg["expected_local_work"]:
        raise RuntimeError(
            f"{label}: local work {work_count} does not identify the W16 "
            f"{path_key} expert ({cfg['expected_local_work']})"
        )
    solution = extract_final_stress(
        src / f"{label}.odb", ROOT / cfg["h5"], cfg["tid"], evidence
    )
    summary = {
        "schema_version": "polycrystal_w19_matched_silent_run_v1",
        "label": label,
        "path_key": path_key,
        "mode": "on",
        "candidate": "validation-best W16 compact path expert",
        "success": True,
        "order_in_pair": None,
        "elapsed_process_wall_including_compile_s": elapsed,
        "abaqus_solver_summary": parse_msg(msg),
        "counters": counters,
        "candidate_identity_check": {
            "expected_w16_local_work": cfg["expected_local_work"],
            "observed_local_work": work_count,
            "passed": True,
        },
        "solution_check": solution,
        "asset_manifest": json.loads((assets / "asset_manifest.json").read_text()),
        "asset_manifest_sha256": sha(assets / "asset_manifest.json"),
        "source_hashes": {
            name: sha(src / name)
            for name in ("online_predict.f", "cpsolver.f", "onlineU.f")
        },
    }
    (evidence / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    shutil.rmtree(work)
    return summary


def run_off(path_key: str, pair: int) -> dict[str, Any]:
    cfg = PATHS[path_key]
    label = f"w19_{path_key}_off_p{pair:02d}"
    work = WORK / label
    if work.exists():
        shutil.rmtree(work)
    src, tmp = work / "src", work / "tmp"
    src.mkdir(parents=True)
    tmp.mkdir(parents=True)
    shutil.copy2(ROOT / cfg["input"], src / "job.inp")
    library = ROOT / "experiments/online_consistent_v3/compiled_online"
    (src / "abaqus_v6.env").write_bytes(
        f'usub_lib_dir="{library}"\n'.encode("ascii")
    )
    evidence = W19 / "runs" / label
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    env = os.environ.copy()
    env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    started = time.time()
    with (evidence / "console.log").open("wb") as log:
        result = subprocess.run(
            [_abq(), f"job={label}", "input=job.inp", "cpus=1", "interactive"],
            cwd=src,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.time() - started
    msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if (
        result.returncode != 0
        or not sta.is_file()
        or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace")
    ):
        raise RuntimeError(f"matched predictor-off run failed: {label}")
    shutil.copy2(msg, evidence / "analysis.msg")
    shutil.copy2(sta, evidence / "analysis.sta")
    summary = {
        "schema_version": "polycrystal_w19_matched_silent_run_v1",
        "label": label,
        "path_key": path_key,
        "mode": "off",
        "candidate": "precompiled predictor off",
        "success": True,
        "order_in_pair": None,
        "elapsed_process_wall_s": elapsed,
        "abaqus_solver_summary": parse_msg(msg),
    }
    (evidence / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    shutil.rmtree(work)
    return summary


def make_report(path_key: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    on = [row["on"] for row in pairs]
    off = [row["off"] for row in pairs]
    on_cpu = np.asarray(
        [r["abaqus_solver_summary"]["total_cpu_s"] for r in on], dtype=float
    )
    off_cpu = np.asarray(
        [r["abaqus_solver_summary"]["total_cpu_s"] for r in off], dtype=float
    )
    on_wall = np.asarray(
        [r["abaqus_solver_summary"]["wallclock_reported_s"] for r in on], dtype=float
    )
    off_wall = np.asarray(
        [r["abaqus_solver_summary"]["wallclock_reported_s"] for r in off], dtype=float
    )
    counters = [r["counters"] for r in on]
    return {
        "schema_version": "polycrystal_w19_matched_silent_timing_v1",
        "status": f"complete_{path_key}_calibration_counterbalanced_pairs",
        "rve": "PC-RVE-CALIBRATION-A-001",
        "path": path_key,
        "candidate": "validation-best W16 compact path expert",
        "design": {
            "pairs": len(pairs),
            "orders": [r["order"] for r in pairs],
            "serial_cpus": 1,
            "analysis_reported_timing": True,
            "compile_time_excluded_from_abaqus_summary": True,
            "purpose": "matched post-W18 silent timing; replaces no historical artifact",
        },
        "pairs": pairs,
        "summary": {
            "on_cpu_s": on_cpu.tolist(),
            "off_cpu_s": off_cpu.tolist(),
            "mean_on_cpu_s": float(on_cpu.mean()),
            "mean_off_cpu_s": float(off_cpu.mean()),
            "mean_paired_cpu_difference_s": float((on_cpu - off_cpu).mean()),
            "paired_cpu_difference_s": (on_cpu - off_cpu).tolist(),
            "on_wall_s": on_wall.tolist(),
            "off_wall_s": off_wall.tolist(),
            "mean_on_wall_s": float(on_wall.mean()),
            "mean_off_wall_s": float(off_wall.mean()),
            "mean_paired_wall_difference_s": float((on_wall - off_wall).mean()),
            "paired_wall_difference_s": (on_wall - off_wall).tolist(),
            "fixed_counters_identical_all_on_runs": all(
                item == counters[0] for item in counters
            ),
            "fixed_counters": counters[0],
            "all_on_runs_identify_w16_candidate": all(
                r["candidate_identity_check"]["passed"] for r in on
            ),
            "all_on_runs_within_solution_tolerance": all(
                r["solution_check"]["within_1e_5_MPa"] for r in on
            ),
        },
        "scope": (
            "One named calibration RVE and one loading path; measurement "
            "repeats are not independent RVEs. Abaqus CPU and reported wall "
            "time have one-second resolution. No population, production-grid, "
            "parallel, or general acceleration claim."
        ),
    }


def main(path_key: str = "tension", pairs: int = 4) -> None:
    if pairs < 2:
        raise ValueError("at least two counterbalanced pairs are required")
    W19.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for pair in range(1, pairs + 1):
        # Counterbalance order: on/off, off/on, on/off, off/on.
        order = ["on", "off"] if pair % 2 else ["off", "on"]
        results: dict[str, dict[str, Any]] = {}
        for mode in order:
            print(f"[W19] {path_key} pair {pair}/{pairs}: {mode}", flush=True)
            results[mode] = run_on(path_key, pair) if mode == "on" else run_off(path_key, pair)
        rows.append({"pair": pair, "order": order, "on": results["on"], "off": results["off"]})
        report = make_report(path_key, rows)
        (W19 / f"{path_key}_matched_timing_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", choices=list(PATHS), default="tension")
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    main(args.path, args.pairs)
