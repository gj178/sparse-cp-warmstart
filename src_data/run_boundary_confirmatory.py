"""Run one frozen method on the untouched 24-trajectory confirmatory cohort."""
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

ROOT = Path(r"D:\lunwen")
CFG = ROOT / "configs" / "boundary_confirmatory_fixed96_v1.json"
OUTROOT = ROOT / "results" / "boundary_method_2026" / "confirmatory"
RUNROOT = ROOT / "experiments" / "boundary_method_2026" / "confirm_runs"
TMPROOT = ROOT / "temp_boundary_confirm"
WRAPPER = str(ROOT / "run_abaqus_with_compilers.cmd")


def expected_csv_rows(path):
    if not path.exists():
        return 0
    with path.open(newline="", encoding="ascii", errors="ignore") as stream:
        return max(0, sum(1 for _ in csv.reader(stream)) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=[
        "persistence", "classical_beta100", "classical_beta050",
        "neural_seed20261224", "neural_seed20261225",
        "neural_seed20261226", "neural_seed20261227", "neural_seed20261228",
    ])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    out = OUTROOT / args.method
    out.mkdir(parents=True, exist_ok=True)
    n = int(cfg["grid"]["requested_increments"])
    expected_rows = 8 * n
    items = [r["trajectory_id"] for r in cfg["trajectories"]]

    def settings():
        if args.method == "persistence":
            spec = cfg["methods"]["persistence"]
            return (
                str(ROOT / spec["library"]), str(ROOT / "experiments" /
                    "online_consistent_v3" / "online_model"),
                spec["mode"], None,
            )
        if args.method.startswith("classical_beta"):
            beta = 1.0 if args.method == "classical_beta100" else 0.5
            spec = cfg["methods"][
                "linear_extrapolation_beta1" if beta == 1.0
                else "damped_extrapolation_beta05"
            ]
            return spec["library"], "", spec["mode"], beta
        seed = int(args.method.split("seed")[1])
        spec = cfg["methods"]["neural_cosine_gate"]
        assets = (
            ROOT / "experiments" / "online_consistent_v3" / "online_model"
            if seed == 20261224 else
            ROOT / "experiments" / "online_consistent_v3" / "assets_models"
            / f"cubic_seed{seed}"
        )
        return str(ROOT / spec["library"]), str(assets), spec["mode"], None

    library, assets, mode, beta = settings()

    def run(pid):
        wd = RUNROOT / args.method / pid
        wd.mkdir(parents=True, exist_ok=True)
        src = (
            ROOT / "experiments" / "boundary_method_2026" / "confirm_inputs"
            / f"N{n}" / pid / f"{pid}.inp"
        )
        dst = wd / f"{pid}.inp"
        shutil.copy2(src, dst)
        (wd / "abaqus_v6.env").write_text(
            f'usub_lib_dir="{library}"\n', encoding="ascii"
        )
        temp = TMPROOT / args.method / pid
        temp.mkdir(parents=True, exist_ok=True)
        csv_path = out / f"{pid}.csv"
        # Fresh confirmatory outputs only: appended stale logs are forbidden.
        if csv_path.exists() or csv_path.with_suffix(".console.log").exists():
            raise RuntimeError(f"refusing to reuse non-empty output for {pid}")
        env = os.environ.copy()
        env.update({
            "TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp),
            "CP_PREDICT_MODE": mode, "CP_PREDICT_ALPHA": "1.0",
            "CP_PREDICT_LOG": str(csv_path),
        })
        if assets:
            env["CP_ASSET_DIR"] = assets
        else:
            env.pop("CP_ASSET_DIR", None)
        if beta is None:
            env.pop("CP_CLASSICAL_BETA", None)
        else:
            env["CP_CLASSICAL_BETA"] = str(beta)
        for key in ["CP_PREDICT_STD_MAX", "CP_PREDICT_TAU_MAX",
                    "CP_PREDICT_STD_HIGH", "CP_GAIN_MODE",
                    "CP_PREDICT_SILENT"]:
            env.pop(key, None)
        short = {
            "persistence": "pers", "classical_beta100": "lin100",
            "classical_beta050": "lin050",
        }.get(args.method, "neu" + args.method[-4:])
        job = f"bm_{short}_{pid[-4:]}"
        log = out / f"{pid}.console.log"
        start = time.time()
        try:
            with log.open("wb") as stream:
                proc = subprocess.run(
                    ["cmd.exe", "/c", WRAPPER, f"job={job}",
                     f"input={pid}.inp", "cpus=1", "interactive"],
                    cwd=str(wd), env=env, stdout=stream,
                    stderr=subprocess.STDOUT, timeout=600,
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
        rows = expected_csv_rows(csv_path)
        return {
            "trajectory_id": pid, "method": args.method, "job": job,
            "returncode": rc, "completed": bool(completed),
            "expected_states": expected_rows, "logged_states": rows,
            "ok": bool(completed and rows == expected_rows),
            "wall_s": round(time.time() - start, 3),
        }

    result_path = out / "run_results.json"
    if result_path.exists():
        raise RuntimeError(f"run already exists: {result_path}")
    results = []
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, pid): pid for pid in items}
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            results.append(row)
            if len(results) % 4 == 0 or not row["ok"] or len(results) == len(items):
                progress = {
                    "method": args.method, "finished": len(results),
                    "total": len(items), "ok": sum(r["ok"] for r in results),
                    "failed_or_incomplete": sum(not r["ok"] for r in results),
                    "elapsed_s": round(time.time() - started, 1),
                }
                (out / "progress.json").write_text(
                    json.dumps(progress, indent=2), encoding="utf-8"
                )
                print("BOUNDARY_CONFIRMATORY", json.dumps(progress), flush=True)
    results.sort(key=lambda r: items.index(r["trajectory_id"]))
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
