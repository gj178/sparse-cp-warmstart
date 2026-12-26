"""Run one frozen sparse-residual study method with the compiled Abaqus UMAT."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "experiments/sparse_residual_2026/sparse_model"
ASSETS = ROOT / "models/sparse_residual_2026/mlp_step004_h24_seed20261226"
WRAPPER = str(ROOT / "run_abaqus_with_compilers.cmd")


def row_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="ascii", errors="ignore") as stream:
        return max(0, sum(1 for _ in csv.reader(stream)) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.method not in cfg["methods"]:
        raise SystemExit(f"unknown method {args.method}")
    method = cfg["methods"][args.method]
    study = cfg["study"]
    library = (
        ROOT / method["library"] if "library" in method else LIBRARY
    ).resolve()
    assets = (
        ROOT / method["assets"] if "assets" in method else ASSETS
    ).resolve()
    out = ROOT / "results/sparse_residual_2026" / study / args.method
    runs = ROOT / "experiments/sparse_residual_2026/runs" / study / args.method
    temp_root = ROOT / "temp_sparse_residual" / study / args.method
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    result_path = out / "run_results.json"
    if result_path.exists():
        raise RuntimeError(f"run already exists: {result_path}")
    n = int(cfg["n"])
    expected_rows = 0 if method.get("silent", False) else 8 * n

    def run(meta):
        pid = meta["trajectory_id"]
        wd = runs / pid
        wd.mkdir(parents=True, exist_ok=True)
        src = ROOT / cfg["input_root"] / pid / f"{pid}.inp"
        dst = wd / f"{pid}.inp"
        shutil.copy2(src, dst)
        (wd / "abaqus_v6.env").write_text(
            f'usub_lib_dir="{library}"\n', encoding="ascii"
        )
        temp = temp_root / pid
        temp.mkdir(parents=True, exist_ok=True)
        csv_path = out / f"{pid}.csv"
        if csv_path.exists() or (out / f"{pid}.console.log").exists():
            raise RuntimeError(f"refusing stale output: {args.method}/{pid}")
        env = os.environ.copy()
        env.update({
            "TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp),
            "CP_ASSET_DIR": str(assets),
            "CP_PREDICT_MODE": method["mode"],
            "CP_PREDICT_LOG": str(csv_path),
            "CP_CLASSICAL_BETA": str(method.get("beta", 0.5)),
            "CP_CLASSICAL_RULE": method.get("rule", "fixed"),
            "CP_RESIDUAL_SCALE": str(method.get("scale", 1.0)),
            "CP_RESIDUAL_COS_MAX": str(method.get("cos_max", 0.99)),
            "CP_PREDICT_ALPHA": str(method.get("predict_alpha", 1.0)),
        })
        if "gain_mode" in method:
            env["CP_GAIN_MODE"] = str(method["gain_mode"])
        else:
            env.pop("CP_GAIN_MODE", None)
        if "max_norm" in method:
            env["CP_RESIDUAL_MAX_NORM"] = str(method["max_norm"])
        else:
            env.pop("CP_RESIDUAL_MAX_NORM", None)
        if "step_scale" in method:
            env["CP_CLASSICAL_STEP_SCALE"] = str(method["step_scale"])
        else:
            env.pop("CP_CLASSICAL_STEP_SCALE", None)
        if method.get("silent", False):
            env["CP_PREDICT_SILENT"] = "1"
        else:
            env.pop("CP_PREDICT_SILENT", None)
        short = method.get("short", args.method[:8])
        job = f"sr_{short}_{pid[-4:]}"
        log = out / f"{pid}.console.log"
        started = time.time()
        try:
            with log.open("wb") as stream:
                proc = subprocess.run(
                    ["cmd.exe", "/c", WRAPPER, f"job={job}",
                     f"input={pid}.inp", "cpus=1", "interactive"],
                    cwd=wd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    timeout=int(cfg.get("timeout_s", 600)),
                )
            rc = proc.returncode
        except Exception as exc:
            rc = -999
            log.write_text(str(exc), encoding="utf-8")
        sta = wd / f"{job}.sta"
        completed = (
            sta.exists()
            and "COMPLETED SUCCESSFULLY" in sta.read_text(errors="ignore")
        )
        rows = row_count(csv_path)
        return {
            "trajectory_id": pid, "method": args.method, "job": job,
            "returncode": int(rc), "completed": bool(completed),
            "expected_states": expected_rows, "logged_states": rows,
            "ok": bool(completed and rows == expected_rows),
            "wall_s": round(time.time() - started, 3),
        }

    items = cfg["trajectories"]
    results = []
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, meta): meta["trajectory_id"] for meta in items}
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            results.append(row)
            if len(results) % 4 == 0 or not row["ok"] or len(results) == len(items):
                progress = {
                    "study": study, "method": args.method,
                    "finished": len(results), "total": len(items),
                    "ok": sum(r["ok"] for r in results),
                    "failed_or_incomplete": sum(not r["ok"] for r in results),
                    "elapsed_s": round(time.time() - started, 1),
                }
                (out / "progress.json").write_text(
                    json.dumps(progress, indent=2), encoding="utf-8"
                )
                print("SPARSE_RESIDUAL", json.dumps(progress), flush=True)
    order = [x["trajectory_id"] for x in items]
    results.sort(key=lambda row: order.index(row["trajectory_id"]))
    result_path.write_text(
        json.dumps({
            "config": str(cfg_path),
            "config_sha256": __import__("hashlib").sha256(cfg_path.read_bytes()).hexdigest(),
            "method": method,
            "results": results,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
