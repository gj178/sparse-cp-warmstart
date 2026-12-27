"""Run real Abaqus/Standard Newton solves with polycrystal-trained predictors.

Each job starts from a frozen D03 RVE input.  ``off`` is the unmodified Oxford
oracle.  ``record`` evaluates and logs the neural prediction without changing
the solver's initial stress.  ``hybrid`` uses the predicted stress as the
inner crystal-plasticity Newton initial guess; the constitutive equations and
convergence tolerances are unchanged, so the accepted solution must remain
identical to the oracle.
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

from .w8_poly_capture import ROOT, T, E, NIP, _abq, sha

W8 = ROOT / "results/polycrystal_w8"
# Precompiled online-enabled library used with CP_PREDICT_MODE=off for the
# cold baseline.  This avoids recompiling and keeps the same instrumented
# solver path while no neural work or initial-guess substitution is active.
ORACLE = ROOT / "experiments/online_consistent_v3/compiled_online"
POLY_GRU_ASSETS = W8 / "assets/poly_gru_ensemble5"
MLP_ASSETS = W8 / "assets/poly_sparse_mlp24"


def _mlp_source(original: str) -> str:
    text = original.replace("nm=1,ce=1000", "nm=1,ce=2000")
    old_decl = "      real(8), save :: wih(5760,nm),whh(12288,nm),bih(192,nm),bhh(192,nm),whead(384,nm),bhead(6,nm)"
    new_decl = "      real(8), save :: w1flat(720),b1(24),w2flat(144),b2(6)"
    if old_decl not in text:
        raise AssertionError("GRU declaration marker missing")
    text = text.replace(old_decl, new_decl, 1)
    text = text.replace("      real(8) :: tmpw(18822),tmpn(72),tmpg(91)", "      real(8) :: tmpm(894),tmpn(72),tmpg(91)", 1)
    old_read = """      do m=1,nm
      u=880+m
      open(u,file=trim(assetdir)//'\\gru_model_'
     + //achar(48+m-1)//'.bin',access='stream',status='old',
     + action='read',iostat=ios)
      if(ios/=0) then;write(*,*) 'ONLINE_PRED open weight failed',m,ios;omode=0;return;end if
      read(u) tmpw;close(u)
      wih(:,m)=tmpw(1:5760);whh(:,m)=tmpw(5761:18048);bih(:,m)=tmpw(18049:18240)
      bhh(:,m)=tmpw(18241:18432);whead(:,m)=tmpw(18433:18816);bhead(:,m)=tmpw(18817:18822)
      end do"""
    new_read = """      u=880
      open(u,file=trim(assetdir)//'\\mlp_model.bin',access='stream',status='old',action='read',iostat=ios)
      if(ios/=0) then;write(*,*) 'ONLINE_PRED open MLP weight failed',ios;omode=0;return;end if
      read(u) tmpm;close(u)
      w1flat=tmpm(1:720);b1=tmpm(721:744);w2flat=tmpm(745:888);b2=tmpm(889:894)"""
    if old_read not in text:
        raise AssertionError("GRU weight read block marker missing")
    text = text.replace(old_read, new_read, 1)
    start = text.index("      pred=0\n      do m=1,nm\n")
    end_marker = "      do i=1,6\n      stdv(i)=sqrt"
    end = text.index(end_marker, start)
    forward = """      do j=1,24
      hn(j)=tanh(b1(j)+dot_product(w1flat((j-1)*30+1:j*30),x))
      end do
      dm=b2
      do k=1,6
      dm(k)=dm(k)+dot_product(w2flat((k-1)*24+1:k*24),hn(1:24))
      end do
      dm=dm*sds+mds;bmat=0;bmat(1,1)=dm(1);bmat(2,2)=dm(2);bmat(3,3)=dm(3);bmat(1,2)=dm(4);bmat(2,1)=dm(4);
     +bmat(1,3)=dm(5);bmat(3,1)=dm(5);bmat(2,3)=dm(6);bmat(3,2)=dm(6);
      vec=matmul(matmul(gt,bmat),G)
      pred=(/vec(1,1),vec(2,2),vec(3,3),vec(1,2),vec(1,3),vec(2,3)/)
      delta(:,1)=pred
"""
    text = text[:start] + forward + text[end:]
    return text


def prepare_source(work: Path, kind: str) -> Path:
    template = ROOT / "experiments/online_consistent_v3/compiled_online"
    src = work / "src"
    tmp = work / "tmp"
    if work.exists():
        shutil.rmtree(work)
    src.mkdir(parents=True)
    tmp.mkdir(parents=True)
    for item in template.glob("*.f"):
        shutil.copy2(item, src / item.name)
    original = (template / "online_predict.f").read_text(encoding="ascii")
    if kind == "mlp":
        generated = _mlp_source(original)
    elif kind in {"gru5_off", "gru5_record", "gru5_hybrid", "gru5_gated"}:
        generated = original.replace("nm=1,ce=1000", "nm=5,ce=2000")
        if generated == original:
            raise AssertionError("GRU constants marker missing")
        if kind == "gru5_gated":
            marker = "      taccept(noel,npt)=.true."
            if marker not in generated:
                raise AssertionError("unconditional accept marker missing")
            generated = generated.replace(marker, "      taccept(noel,npt)=(tstd(noel,npt)<=stdcut)", 1)
    else:
        raise ValueError(kind)
    (src / "online_predict.f").write_text(generated, encoding="ascii", newline="\n")
    return src


def parse_msg(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    def grab(pattern: str, cast=float):
        m = re.search(pattern, text, re.M)
        return cast(m.group(1)) if m else None
    return {
        "completed_increments": grab(r"TOTAL OF\s+(\d+)\s+INCREMENTS", int),
        "cutbacks": grab(r"^\s*(\d+)\s+CUTBACKS", int) if re.search(r"^\s*(\d+)\s+CUTBACKS", text, re.M) else None,
        "global_newton_iterations_including_contact": grab(r"^\s*(\d+)\s+ITERATIONS INCLUDING", int) if re.search(r"^\s*(\d+)\s+ITERATIONS INCLUDING", text, re.M) else None,
        "equation_solves": grab(r"^\s*(\d+)\s+PASSES THROUGH THE EQUATION SOLVER", int) if re.search(r"^\s*(\d+)\s+PASSES THROUGH THE EQUATION SOLVER", text, re.M) else None,
        "user_cpu_s": grab(r"USER TIME \(SEC\)\s*=\s*([0-9.Ee+-]+)"),
        "total_cpu_s": grab(r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.Ee+-]+)"),
        "wallclock_reported_s": grab(r"WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.]+)"),
    }


def parse_prediction_log(path: Path, expected_rows: int = T * E * NIP) -> tuple[dict[str, Any], pd.DataFrame]:
    f = pd.read_csv(path)
    required = {"mode", "kinc", "kstep", "noel", "npt", "accept", "used", "stdmax", "local_iters"}
    if not required.issubset(f.columns):
        raise AssertionError(f"prediction log columns missing: {required - set(f.columns)}")
    if len(f) != expected_rows:
        raise AssertionError(f"prediction log rows {len(f)} expected {expected_rows}")
    if not np.array_equal(f.kinc.to_numpy(int), np.repeat(np.arange(1, T + 1), E * NIP)):
        raise AssertionError("prediction log increment order")
    used = f.used.to_numpy(int)
    accept = f.accept.to_numpy(int)
    summary = {
        "rows": len(f), "used_calls": int(used.sum()), "accepted_by_gate": int(accept.sum()),
        "used_fraction": float(used.mean()), "local_newton_work_sum": int(f.local_iters.sum()),
        "local_newton_work_mean_per_point_state": float(f.local_iters.mean()),
        "local_newton_work_max_per_point_state": int(f.local_iters.max()),
        "stdmax_MPa": {"min": float(f.stdmax.min()), "median": float(f.stdmax.median()), "p90": float(f.stdmax.quantile(0.9)), "max": float(f.stdmax.max())},
        "finite_prediction": bool(np.isfinite(f[[f"delta{i}" for i in range(1, 7)]].to_numpy()).all()),
    }
    return summary, f


def _run_off(work: Path, input_path: Path, label: str, tmp: Path, env: dict[str, str]) -> tuple[subprocess.CompletedProcess, Path, Path]:
    src = work / "src"
    src.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, src / "job.inp")
    (src / "abaqus_v6.env").write_bytes(f'usub_lib_dir="{ORACLE}"\n'.encode("ascii"))
    evidence = W8 / "newton" / label
    evidence.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={label}", "input=job.inp", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    (evidence / "elapsed.json").write_text(json.dumps({"process_wall_including_driver_s": time.time() - started, "oracle_no_predictor": True}) + "\n")
    return result, src, evidence


def run(kind: str, input_path: Path, label: str, asset_dir: Path | None = None, alpha: float = 1.0, std_cutoff: float | None = None) -> dict[str, Any]:
    work = ROOT / "temp_w8_online" / label
    if work.exists():
        shutil.rmtree(work)
    tmp = work / "tmp"
    env = os.environ.copy()
    env["TMP"] = str(tmp); env["TEMP"] = str(tmp); env["TMPDIR"] = str(tmp)
    evidence = W8 / "newton" / label
    evidence.mkdir(parents=True, exist_ok=True)
    raw_log = evidence / "predict_log.csv"
    if kind == "off":
        result, src, evidence = _run_off(work, input_path, label, tmp, env)
        if result.returncode != 0:
            raise RuntimeError(f"off oracle job failed: {evidence}")
    else:
        src = prepare_source(work, kind)
        shutil.copy2(input_path, src / "job.inp")
        if asset_dir is None:
            asset_dir = MLP_ASSETS if kind == "mlp" else POLY_GRU_ASSETS
        env["CP_ASSET_DIR"] = str(asset_dir)
        env["CP_PREDICT_MODE"] = "record" if kind in {"gru5_record", "mlp_record"} else "hybrid"
        env["CP_PREDICT_LOG"] = str(raw_log)
        env["CP_PREDICT_ALPHA"] = str(alpha)
        env["CP_PREDICT_STD_MAX"] = str(1.0e30 if std_cutoff is None else std_cutoff)
        env["CP_PREDICT_SILENT"] = "0"
        if raw_log.exists():
            raw_log.unlink()
        started = time.time()
        with (evidence / "console.log").open("wb") as handle:
            result = subprocess.run([_abq(), f"job={label}", "input=job.inp", "user=onlineU.f", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
        (evidence / "elapsed.json").write_text(json.dumps({"process_wall_including_compile_s": time.time() - started}) + "\n")
        if result.returncode != 0 or not raw_log.is_file():
            raise RuntimeError(f"online job failed: {evidence}")
    msg = src / f"{label}.msg"
    sta = src / f"{label}.sta"
    if not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError(f"job did not complete: {evidence}")
    shutil.copy2(msg, evidence / "analysis.msg")
    shutil.copy2(sta, evidence / "analysis.sta")
    summary: dict[str, Any] = {
        "schema_version": "polycrystal_w8_real_newton_job_v1", "label": label, "kind": kind, "input": str(input_path.relative_to(ROOT)).replace("\\", "/"), "input_sha256": sha(input_path),
        "success": True, "abaqus_solver_summary": parse_msg(msg),
    }
    if kind != "off":
        pred_summary, frame = parse_prediction_log(raw_log)
        summary["prediction_and_local_newton"] = pred_summary
        summary["settings"] = {"alpha": alpha, "std_cutoff_MPa": std_cutoff, "mode": env["CP_PREDICT_MODE"], "asset_dir": str(asset_dir.relative_to(ROOT)).replace("\\", "/"), "asset_manifest_sha256": sha(asset_dir / "asset_manifest.json")}
        # Compact deterministic gzip is the review artifact; raw per-call log is local only.
        gz = evidence / "predict_log.csv.gz"
        with raw_log.open("rb") as source, gzip.open(gz, "wb", compresslevel=6) as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        summary["prediction_log_gzip"] = {"path": str(gz.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(gz), "raw_sha256": sha(raw_log), "raw_deleted_after_gzip": True}
        raw_log.unlink()
    # Extract the final stress while the ODB still exists.  This independently
    # checks that changing only the initial guess did not change the solution.
    final_csv = evidence / "final_stress_ip.csv"
    cmd = [_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(src / f"{label}.odb"), "--out", str(final_csv)]
    extracted = subprocess.run(cmd, cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((extracted.stdout or "") + (extracted.stderr or ""), encoding="utf-8")
    if extracted.returncode != 0 or not final_csv.is_file():
        raise RuntimeError(f"final stress extraction failed: {evidence}")
    final = pd.read_csv(final_csv).sort_values(["element", "ip"])
    stress = final[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    summary["solution_check"] = {"final_stress_rows": len(final), "final_stress_csv_sha256": sha(final_csv), "final_stress_gzip_sha256": None}
    # Store compressed final stress, removing the redundant 1.6 MB text copy.
    fgz = evidence / "final_stress_ip.csv.gz"
    with final_csv.open("rb") as source, gzip.open(fgz, "wb", compresslevel=6) as destination:
        shutil.copyfileobj(source, destination)
    final_csv.unlink()
    summary["solution_check"]["final_stress_gzip_sha256"] = sha(fgz)
    summary["solution_check"]["final_stress_gzip"] = str(fgz.relative_to(ROOT)).replace("\\", "/")
    input_text = str(input_path).replace("\\", "/")
    rve = "PC-RVE-CALIBRATION-A-001" if "PC-RVE-CALIBRATION-A-001" in input_text else ("PC-RVE-FINAL-A-001" if "PC-RVE-FINAL-A-001" in input_text else None)
    if rve is not None:
        h5_role = "calibration" if rve == "PC-RVE-CALIBRATION-A-001" else "final"
        h5 = ROOT / "data_polycrystal_w8" / h5_role / f"{rve}-UNIAXIAL-accepted-v1.h5"
        with h5py.File(h5, "r") as handle:
            truth = handle["trajectories"][rve]["truth_stress_global"][-1].astype(np.float64)
        diff = stress - truth
        summary["solution_check"]["max_abs_final_stress_vs_original_abaqus_capture_MPa"] = float(np.max(np.abs(diff)))
        summary["solution_check"]["rmse_final_stress_vs_original_abaqus_capture_MPa"] = float(np.sqrt(np.mean(diff * diff)))
        summary["solution_check"]["accepted_solution_unchanged_at_1e-6_MPa"] = bool(float(np.max(np.abs(diff))) <= 1e-6)
    (evidence / "job_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["off", "gru5_record", "gru5_hybrid", "gru5_gated", "mlp"])
    ap.add_argument("--rve", required=True, choices=["calibration", "final"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--std-cutoff", type=float)
    args = ap.parse_args()
    rve_id = {"calibration": "PC-RVE-CALIBRATION-A-001", "final": "PC-RVE-FINAL-A-001"}[args.rve]
    input_path = ROOT / "experiments/polycrystal_w8/loaded_inputs" / f"{rve_id}__W5_UNIAXIAL_TENSION.inp"
    result = run(args.kind, input_path, args.label, alpha=args.alpha, std_cutoff=args.std_cutoff)
    print("W8_NEWTON_DONE", json.dumps({"label": args.label, "solver": result["abaqus_solver_summary"], "prediction": result.get("prediction_and_local_newton"), "solution": result["solution_check"]}), flush=True)


if __name__ == "__main__":
    main()
