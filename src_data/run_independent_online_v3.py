"""Run frozen v3 model on independent calibration trajectories, precompiled.

Modes: record (unchanged solution, log baseline iterations/predictions) and
hybrid (use every accepted prediction as initial stress; retain exact NR).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(r"D:\lunwen")
BASE = ROOT / "experiments" / "online_consistent_v3"
RUNROOT = BASE / "independent_runs"
LIB = BASE / "compiled_online"
ASSETS = BASE / "online_model"
OUT = ROOT / "results" / "independent_online_v3"
WRAPPER = str(ROOT / "run_abaqus_with_compilers.cmd")
TEMPBASE = ROOT / "temp_independent_online_v3"


def completed(pid, mode, wd):
    sta = wd / f"ind_{mode}_{pid}.sta"
    log = OUT / f"{mode}_{pid}.csv"
    return sta.exists() and "COMPLETED SUCCESSFULLY" in sta.read_text(errors="ignore") and log.exists() and log.stat().st_size > 1000


def run(item):
    pid, mode = item
    wd = RUNROOT / mode / pid
    wd.mkdir(parents=True, exist_ok=True)
    if completed(pid, mode, wd):
        return {"pid": pid, "mode": mode, "ok": True, "reused": True}
    src = ROOT / "abaqus" / "formal_v1" / "runs" / pid / f"{pid}.inp"
    dst = wd / f"{pid}.inp"
    if not dst.exists():
        shutil.copy2(src, dst)
    (wd / "abaqus_v6.env").write_text(f'usub_lib_dir="{LIB}"\n', encoding="ascii")
    tmp = TEMPBASE / f"{mode}_{pid}"
    tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp), "CP_ASSET_DIR": str(ASSETS),
                "CP_PREDICT_MODE": mode, "CP_PREDICT_ALPHA": "1.0", "CP_PREDICT_LOG": str(OUT / f"{mode}_{pid}.csv")})
    for k in ["CP_PREDICT_STD_MAX", "CP_PREDICT_TAU_MAX", "CP_PREDICT_STD_HIGH", "CP_GAIN_MODE"]:
        env.pop(k, None)
    log = OUT / f"{mode}_{pid}.console.log"
    job = f"ind_{mode}_{pid}"
    cmd = ["cmd.exe", "/c", WRAPPER, f"job={job}", f"input={pid}.inp", "cpus=1", "interactive"]
    t = time.time()
    try:
        with log.open("wb") as f:
            p = subprocess.run(cmd, cwd=str(wd), env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
        rc = p.returncode
    except Exception as e:
        rc = -999
        log.write_text(str(e), encoding="utf-8")
    return {"pid": pid, "mode": mode, "ok": completed(pid, mode, wd), "returncode": rc, "wall_s": round(time.time() - t, 3), "reused": False}


def main():
    global OUT, ASSETS, RUNROOT, TEMPBASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["record", "hybrid"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--assets", default=None)
    ap.add_argument("--model-tag", default="")
    args = ap.parse_args()
    ASSETS = Path(args.assets) if args.assets else ASSETS
    if args.model_tag:
        OUT = ROOT / "results" / "independent_online_v3_models" / args.model_tag
        RUNROOT = BASE / "independent_runs_models" / args.model_tag
        TEMPBASE = ROOT / f"temp_independent_online_v3_{args.model_tag}"
    cfg = json.loads((ROOT / "configs" / "independent_online_v3_calibration.json").read_text())
    ids = args.ids or [r["trajectory_id"] for r in cfg["trajectories"]]
    OUT.mkdir(parents=True, exist_ok=True)
    TEMPBASE.mkdir(parents=True, exist_ok=True)
    items = [(pid, mode) for mode in args.modes for pid in ids if not completed(pid, mode, RUNROOT / mode / pid)]
    print("INDEPENDENT_V3", args.modes, "pending", len(items), "workers", args.workers, flush=True)
    res = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(run, x) for x in items]):
            r = fut.result(); res.append(r)
            if len(res) % 4 == 0 or not r["ok"] or len(res) == len(items):
                prog = {"finished": len(res), "total": len(items), "ok": sum(x["ok"] for x in res), "failed": sum(not x["ok"] for x in res), "elapsed_s": round(time.time() - t0, 1)}
                (OUT / "progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
                print("INDEPENDENT_V3", json.dumps(prog), flush=True)
    (OUT / f"results_{'_'.join(args.modes)}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
