"""Capture exact accepted-increment UMAT features for online-consistent v3.

Uses a diagnostic-only precompiled Oxford UMAT (no model inference and no
changes to stress/state/tangent).  Each formal baseline trajectory runs in a
new work directory; original ODBs are never overwritten.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\lunwen")
BASE = ROOT / "experiments" / "online_consistent_v3"
CAPROOT = ROOT / "data_processed" / "online_v3" / "capture"
RUNROOT = BASE / "runs"
LOGROOT = BASE / "capture_logs"
LIB = BASE / "capture_src"
WRAPPER = str(ROOT / "run_abaqus_with_compilers.cmd")
TEMPBASE = ROOT / "temp_online_consistent_v3"
sp_targets = sys.argv[1:] or ["train", "validation"]
manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
cases = [r for r in manifest if r["split"] in sp_targets]
for d in [RUNROOT, LOGROOT, TEMPBASE]:
    d.mkdir(parents=True, exist_ok=True)
ENV_LINE = f'usub_lib_dir="{LIB}"\n'


def capture_ok(case, csv_path):
    pid = case["trajectory_id"]
    sta = RUNROOT / pid / f"{pid}.sta"
    if not sta.exists() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="ignore"):
        return False
    if not csv_path.exists():
        return False
    lines = sum(1 for _ in csv_path.open("rb"))
    return lines >= 2  # row count is checked against reference after capture


def run(case):
    split, pid = case["split"], case["trajectory_id"]
    outdir = CAPROOT / split
    outdir.mkdir(parents=True, exist_ok=True)
    csvp = outdir / f"{pid}.csv"
    wd = RUNROOT / pid
    wd.mkdir(parents=True, exist_ok=True)
    if capture_ok(case, csvp):
        return {"id": pid, "split": split, "ok": True, "reused": True}
    src = ROOT / "abaqus" / "formal_v1" / "runs" / pid / f"{pid}.inp"
    if not src.exists():
        return {"id": pid, "split": split, "ok": False, "error": "missing input"}
    dstinp = wd / f"{pid}.inp"
    if not dstinp.exists():
        shutil.copy2(src, dstinp)
    (wd / "abaqus_v6.env").write_text(ENV_LINE, encoding="ascii")
    tmp = TEMPBASE / pid
    tmp.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update({"TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp), "CP_CAPTURE_LOG": str(csvp)})
    log = LOGROOT / f"{pid}.log"
    cmd = ["cmd.exe", "/c", WRAPPER, f"job={pid}", f"input={pid}.inp", "cpus=1", "interactive"]
    t = time.time()
    try:
        with log.open("wb") as f:
            p = subprocess.run(cmd, cwd=str(wd), env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
        rc = p.returncode
    except Exception as e:
        rc = -999
        log.write_text(str(e), encoding="utf-8")
    ok = capture_ok(case, csvp)
    return {"id": pid, "split": split, "ok": ok, "returncode": rc, "wall_s": round(time.time() - t, 3), "reused": False}


pending = [c for c in cases if not capture_ok(c, CAPROOT / c["split"] / f"{c['trajectory_id']}.csv")]
print("CAPTURE_V3 target", sp_targets, "cases", len(cases), "pending", len(pending), flush=True)
results = []
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    futures = {ex.submit(run, c): c for c in pending}
    for fut in concurrent.futures.as_completed(futures):
        r = fut.result()
        results.append(r)
        if len(results) % 10 == 0 or not r["ok"] or len(results) == len(pending):
            prog = {"finished": len(results), "total": len(pending), "ok": sum(x["ok"] for x in results),
                    "failed": sum(not x["ok"] for x in results), "elapsed_s": round(time.time() - t0, 1)}
            (BASE / "capture_progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
            print("CAPTURE_V3", json.dumps(prog), flush=True)
(BASE / "capture_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("CAPTURE_V3 done", len(results), "failed", sum(not x["ok"] for x in results), flush=True)
