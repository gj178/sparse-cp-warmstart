"""Generate the four previously sealed formal_v1 test splits.

The protocol, manifest, UMAT and shared library are unchanged.  Outputs go to
separate result/log directories so this execution can be audited as the first
test read.  Models are already frozen before this script is invoked.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(r"D:\lunwen")
manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
TEST_SPLITS = ["test_interpolation", "test_unseen_orientation", "test_unseen_path", "test_combined_ood"]
cases = [x for x in manifest if x["split"] in TEST_SPLITS]
WORKERS = 8
wrapper = str(ROOT / "run_abaqus_with_compilers.cmd")
out = ROOT / "results" / "final_test_v2"
logs = out / "job_console"
logs.mkdir(parents=True, exist_ok=True)
tempbase = ROOT / "temp_formal_test_v2"
tempbase.mkdir(exist_ok=True)
runroot = ROOT / "abaqus" / "formal_v1" / "runs"
ENV_LINE = 'usub_lib_dir="D:\\\\lunwen\\\\abaqus\\\\compiled_oracle"\n'


def completed(c):
    p = runroot / c["trajectory_id"] / (c["trajectory_id"] + ".sta")
    try:
        return p.exists() and "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in p.read_text(errors="ignore")
    except Exception:
        return False


pending = [c for c in cases if not completed(c)]
print("FORMAL_TEST_V2 start pending", len(pending), "completed", len(cases) - len(pending), "workers", WORKERS, flush=True)


def run(case):
    pid = case["trajectory_id"]
    wd = runroot / pid
    temp = tempbase / pid
    temp.mkdir(exist_ok=True)
    (wd / "abaqus_v6.env").write_text(ENV_LINE, encoding="ascii")
    inp = wd / (pid + ".inp")
    if not inp.exists():
        return {"id": pid, "split": case["split"], "ok": False, "error": "input missing"}
    env = os.environ.copy()
    env["TEMP"] = str(temp)
    env["TMP"] = str(temp)
    cmd = ["cmd.exe", "/c", wrapper, f"job={pid}", f"input={pid}.inp", "cpus=1", "interactive"]
    t = time.time()
    log = logs / f"{pid}.log"
    try:
        with log.open("wb") as f:
            p = subprocess.run(cmd, cwd=str(wd), env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
        rc = p.returncode
    except Exception as e:
        rc = -999
        log.write_text(str(e), encoding="utf-8")
    return {"id": pid, "split": case["split"], "ok": completed(case), "returncode": rc, "wall_s": round(time.time() - t, 3)}


res = []
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    fut = {ex.submit(run, c): c for c in pending}
    for f in concurrent.futures.as_completed(fut):
        r = f.result()
        res.append(r)
        if len(res) % 10 == 0 or not r["ok"] or len(res) == len(pending):
            prog = {
                "finished": len(res), "total": len(pending), "ok": sum(x["ok"] for x in res),
                "failed": sum(not x["ok"] for x in res), "elapsed_s": round(time.time() - t0, 1),
            }
            (out / "test_progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
            print("FORMAL_TEST_V2 progress", json.dumps(prog), flush=True)
            if not r["ok"]:
                print("FORMAL_TEST_V2 FAILURE", json.dumps(r), flush=True)
(out / "test_worker_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("FORMAL_TEST_V2 finished ok", sum(x["ok"] for x in res), "failed", sum(not x["ok"] for x in res), flush=True)
