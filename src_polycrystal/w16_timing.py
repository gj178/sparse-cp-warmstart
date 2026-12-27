"""Historical W9/W10 H32 silent timing originally filed under W16.

This helper calls W10's ``run_optimized`` and therefore loads the W9
``poly_compact_gru32_seed20261224`` asset.  It is not the W16 path-specific
expert timing.  The matched W16 experiment is implemented separately in
``w19_matched_silent_timing.py``; this historical artifact is retained so its
recorded numbers and hashes remain auditable.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .w8_newton_eval import parse_msg
from .w8_poly_capture import _abq
from .w10_s06 import run as run_optimized, W10

ROOT = Path(__file__).resolve().parents[1]
W16 = ROOT / "results/polycrystal_w16"
INPUT = ROOT / "experiments/polycrystal_w8/loaded_inputs/PC-RVE-CALIBRATION-A-001__W5_UNIAXIAL_TENSION.inp"


def run_off(label: str) -> dict[str, Any]:
    work = ROOT / "temp_w16_timing" / label; src, tmp = work / "src", work / "tmp"
    if work.exists(): shutil.rmtree(work)
    src.mkdir(parents=True); tmp.mkdir(parents=True); shutil.copy2(INPUT, src / "job.inp")
    lib = ROOT / "experiments/online_consistent_v3/compiled_online"; (src / "abaqus_v6.env").write_bytes(f'usub_lib_dir="{lib}"\n'.encode("ascii"))
    evidence = W16 / "timing" / label; evidence.mkdir(parents=True, exist_ok=True); env = os.environ.copy(); env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    started = time.time()
    with (evidence / "console.log").open("wb") as h:
        res = subprocess.run([_abq(), f"job={label}", "input=job.inp", "cpus=1", "interactive"], cwd=src, env=env, stdout=h, stderr=subprocess.STDOUT)
    elapsed = time.time() - started; msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if res.returncode != 0 or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"): raise RuntimeError(f"off timing failed {label}")
    shutil.copy2(msg, evidence / "analysis.msg"); shutil.copy2(sta, evidence / "analysis.sta")
    summary = {"label": label, "kind": "off", "success": True, "abaqus_solver_summary": parse_msg(msg), "process_wall_including_driver_s": elapsed}
    (evidence / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n"); return summary


def main(pairs: int = 3) -> None:
    W16.mkdir(parents=True, exist_ok=True); rows = []
    for i in range(1, pairs + 1):
        label = f"timing_opt_{i}"; opt = run_optimized(label, 1)
        # w10_s06 stores under results/w10; make W16 evidence pointer by copying summary.
        (W16 / "timing").mkdir(parents=True, exist_ok=True); dst = W16 / "timing" / label; dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(W10 / f"s06/{label}/run_summary.json", dst / "run_summary.json")
        off = run_off(f"timing_off_{i}")
        rows.append({"pair": i, "order": ["on", "off"], "optimized": {"total_cpu_s": opt["abaqus_solver_summary"]["total_cpu_s"], "wall_s": opt["abaqus_solver_summary"]["wallclock_reported_s"], "counters": opt["fixed_counter_lines"][0] if opt["fixed_counter_lines"] else None}, "off": {"total_cpu_s": off["abaqus_solver_summary"]["total_cpu_s"], "wall_s": off["abaqus_solver_summary"]["wallclock_reported_s"]}})
        (W16 / "timing_interim.json").write_text(json.dumps(rows, indent=2) + "\n")
    report = {"schema_version": "polycrystal_w16_alternating_timing_v1", "status": "historical_w9_h32_not_w16_path_expert", "rve": "PC-RVE-CALIBRATION-A-001", "pairs": rows, "actual_candidate": "W9 distilled GRU32 seed20261224 cached asset loaded by W10 run_optimized", "not_w16_path_expert": True, "superseded_for_w16_claims_by": "results/polycrystal_w19/tension_matched_timing_report.json", "scope": "historical serial cpus=1 W9/W10 H32+once cache+fixed counters versus precompiled predictor-off; not the W16 path expert; no production-grid or parallel claim", "note": "Each optimized job is compiled before analysis; compile time excluded by Abaqus analysis.msg summary and included only in separate process wall field."}
    (W16 / "alternating_timing_report.json").write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", type=int, default=3); args = ap.parse_args(); main(args.pairs)
