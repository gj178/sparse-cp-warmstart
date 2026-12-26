"""Isolated alternating timing of the strong classical base and sparse residual."""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/sparse_residual_final_v1.json"
LIBRARY = ROOT / "experiments/sparse_residual_2026/sparse_model"
ASSETS = ROOT / "models/sparse_residual_2026/mlp_step004_h24_seed20261226"
WRAPPER = str(ROOT / "run_abaqus_with_compilers.cmd")


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    ids = [x["trajectory_id"] for x in cfg["trajectories"]]
    results = {}
    for method in ["classical_step004", "sparse_gate090_alpha075"]:
        rr = json.loads(
            (ROOT / "results/sparse_residual_2026/final_v1" / method /
             "run_results.json").read_text()
        )["results"]
        results[method] = {x["trajectory_id"] for x in rr if x["ok"]}
    complete = [pid for pid in ids if all(pid in s for s in results.values())]
    out = ROOT / "results/sparse_residual_2026/timing_v1"
    runs = ROOT / "experiments/sparse_residual_2026/timing_v1"
    temp = ROOT / "temp_sparse_timing_v1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    methods = {
        "classical_step004": {
            "mode": "classic", "beta": "0.5", "rule": "step_size",
            "step_scale": "0.004", "scale": "0.0", "cos_max": "0.90",
        },
        "sparse_gate090_alpha075": {
            "mode": "hybrid", "beta": "0.5", "rule": "step_size",
            "step_scale": "0.004", "scale": "0.75", "cos_max": "0.90",
        },
    }
    for ii, pid in enumerate(complete):
        order = (
            ["classical_step004", "sparse_gate090_alpha075"]
            if ii % 2 == 0 else
            ["sparse_gate090_alpha075", "classical_step004"]
        )
        pair = {"trajectory_id": pid, "order": order}
        for method in order:
            spec = methods[method]
            wd = runs / pid / method
            wd.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                ROOT / cfg["input_root"] / pid / f"{pid}.inp",
                wd / f"{pid}.inp",
            )
            (wd / "abaqus_v6.env").write_text(
                f'usub_lib_dir="{LIBRARY}"\n', encoding="ascii"
            )
            tdir = temp / pid / method
            tdir.mkdir(parents=True, exist_ok=True)
            short = "sp" if method.startswith("sparse") else "cl"
            job = f"tm_{short}_{pid[-4:]}"
            env = os.environ.copy()
            env.update({
                "TEMP": str(tdir), "TMP": str(tdir), "TMPDIR": str(tdir),
                "CP_ASSET_DIR": str(ASSETS), "CP_PREDICT_MODE": spec["mode"],
                "CP_CLASSICAL_BETA": spec["beta"],
                "CP_CLASSICAL_RULE": spec["rule"],
                "CP_CLASSICAL_STEP_SCALE": spec["step_scale"],
                "CP_RESIDUAL_SCALE": spec["scale"],
                "CP_RESIDUAL_COS_MAX": spec["cos_max"],
                "CP_RESIDUAL_MAX_NORM": "60.0",
                "CP_PREDICT_SILENT": "1",
            })
            started = time.perf_counter()
            with (out / f"timing_{pid}_{short}.console.log").open("wb") as stream:
                proc = subprocess.run(
                    ["cmd.exe", "/c", WRAPPER, f"job={job}",
                     f"input={pid}.inp", "cpus=1", "interactive"],
                    cwd=wd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    timeout=600,
                )
            wall = time.perf_counter() - started
            sta = wd / f"{job}.sta"
            dat = wd / f"{job}.dat"
            completed = (
                sta.exists()
                and "COMPLETED SUCCESSFULLY" in sta.read_text(errors="ignore")
            )
            cpu = None
            if dat.exists():
                found = re.findall(
                    r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.]+)",
                    dat.read_text(errors="ignore"),
                )
                if found:
                    cpu = float(found[-1])
            pair[method] = {
                "returncode": int(proc.returncode), "completed": bool(completed),
                "wall_s": wall, "abaqus_cpu_s": cpu,
            }
            print(json.dumps({
                "trajectory": pid, "method": method,
                "completed": completed, "wall_s": round(wall, 3),
                "abaqus_cpu_s": cpu,
                "finished_pairs": ii + 1 if method == order[-1] else ii,
            }), flush=True)
        rows.append(pair)
    csv_path = out / "timing_by_trajectory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "trajectory_id", "order", "classical_wall_s", "sparse_wall_s",
            "wall_difference_s", "wall_difference_percent",
            "classical_abaqus_cpu_s", "sparse_abaqus_cpu_s",
            "cpu_difference_s", "cpu_difference_percent",
        ])
        writer.writeheader()
        for row in rows:
            b, s = row["classical_step004"], row["sparse_gate090_alpha075"]
            writer.writerow({
                "trajectory_id": row["trajectory_id"], "order": "|".join(row["order"]),
                "classical_wall_s": b["wall_s"], "sparse_wall_s": s["wall_s"],
                "wall_difference_s": s["wall_s"] - b["wall_s"],
                "wall_difference_percent": 100 * (s["wall_s"] - b["wall_s"]) / b["wall_s"],
                "classical_abaqus_cpu_s": b["abaqus_cpu_s"],
                "sparse_abaqus_cpu_s": s["abaqus_cpu_s"],
                "cpu_difference_s": (
                    s["abaqus_cpu_s"] - b["abaqus_cpu_s"]
                    if s["abaqus_cpu_s"] is not None and b["abaqus_cpu_s"] is not None else None
                ),
                "cpu_difference_percent": (
                    100 * (s["abaqus_cpu_s"] - b["abaqus_cpu_s"]) / b["abaqus_cpu_s"]
                    if s["abaqus_cpu_s"] is not None and b["abaqus_cpu_s"] not in (None, 0) else None
                ),
            })
    (out / "timing_pairs.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"pairs": len(rows), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
