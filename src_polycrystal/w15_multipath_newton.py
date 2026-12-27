"""W15 calibration-only real Newton diagnostic for path-routed experts."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

from .w8_newton_eval import parse_msg
from .w8_poly_capture import E, NIP, _abq, sha
from .w9_inference import TEMPLATE, add_cache_instrumentation, grade_gru_source
from .w12_normalize import ROOT as ROOT2

ROOT = Path(__file__).resolve().parents[1]
W15 = ROOT / "results/polycrystal_w15"
INHERITED = ROOT / "experiments/online_consistent_v3/online_model"
DISTILL5 = W15 / "assets/distill32_ensemble5"
SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
PATHS = {
    "tension": {"rfe": "tension", "h5": "data_polycrystal_w8/calibration/PC-RVE-CALIBRATION-A-001-UNIAXIAL-accepted-v1.h5", "tid": "PC-RVE-CALIBRATION-A-001", "input": "experiments/polycrystal_w8/loaded_inputs/PC-RVE-CALIBRATION-A-001__W5_UNIAXIAL_TENSION.inp", "increments": 25, "expert": "inherited_single"},
    "compression": {"h5": "data_polycrystal_w12/multipath/PC-RVE-CALIBRATION-A-001__compression-accepted-v1.h5", "tid": "PC-RVE-CALIBRATION-A-001__compression", "input": "experiments/polycrystal_w12/d09/inputs/PC-RVE-CALIBRATION-A-001__compression.inp", "increments": 25, "expert": "inherited_single"},
    "shear": {"h5": "data_polycrystal_w12/multipath/PC-RVE-CALIBRATION-A-001__shear-accepted-v1.h5", "tid": "PC-RVE-CALIBRATION-A-001__shear", "input": "experiments/polycrystal_w12/d09/inputs/PC-RVE-CALIBRATION-A-001__shear.inp", "increments": 25, "expert": "inherited_single"},
    "nonprop": {"h5": "data_polycrystal_w12/multipath/PC-RVE-CALIBRATION-A-001__nonprop-accepted-v1.h5", "tid": "PC-RVE-CALIBRATION-A-001__nonprop", "input": "experiments/polycrystal_w12/d09/inputs/PC-RVE-CALIBRATION-A-001__nonprop.inp", "increments": 45, "expert": "distill5"},
}


def export_distill5() -> dict[str, Any]:
    DISTILL5.mkdir(parents=True, exist_ok=True)
    norm = json.loads((ROOT / "data_polycrystal_w12/normalizer_multipath_train_only_v1.json").read_text())
    im, isc, om, osc = [np.asarray(norm[k], dtype="<f8") for k in ("input_mean", "input_scale", "target_mean", "target_scale")]
    normalizer = np.concatenate([im[:6], isc[:6], im[6:12], isc[6:12], im[12:18], isc[12:18], im[18:30], isc[18:30], om, osc]); normalizer.tofile(DISTILL5 / "residual_normalizer.bin")
    keys = ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "head.weight", "head.bias"]
    members = []
    for i, seed in enumerate(SEEDS):
        p = ROOT / f"models/polycrystal_w14/distill_gru32_seed{seed}/student.pt"; obj = torch.load(p, map_location="cpu", weights_only=False)
        flat = np.concatenate([obj["state_dict"][k].detach().cpu().numpy().astype("<f8").ravel() for k in keys]); assert flat.size == 3 * 32 * 30 + 3 * 32 * 32 + 3 * 32 + 3 * 32 + 6 * 32 + 6
        dst = DISTILL5 / f"gru_model_{i}.bin"; flat.tofile(dst); members.append({"index": i, "seed": seed, "checkpoint": str(p.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": sha(p), "binary_sha256": sha(dst)})
    m = {"schema_version": "polycrystal_w15_assets_v1", "kind": "five_w14_distilled_gru32", "members": members, "normalizer_bin_sha256": sha(DISTILL5 / "residual_normalizer.bin")}
    (DISTILL5 / "asset_manifest.json").write_text(json.dumps(m, indent=2) + "\n"); return m


def source_for(expert: str, work: Path, gated: bool = False, pre_sdv_max: float | None = None) -> tuple[Path, Path]:
    src, tmp = work / "src", work / "tmp"
    if work.exists(): shutil.rmtree(work)
    src.mkdir(parents=True); tmp.mkdir(parents=True)
    for p in TEMPLATE.glob("*.f"): shutil.copy2(p, src / p.name)
    original = (TEMPLATE / "online_predict.f").read_text(encoding="ascii")
    if expert == "path32":
        text = add_cache_instrumentation(grade_gru_source(original, 32))
    elif expert == "inherited_single":
        text = add_cache_instrumentation(original.replace("nm=1,ce=1000", "nm=1,ce=2000"))
    else:
        text = grade_gru_source(original, 32).replace("nm=1,ce=2000", "nm=5,ce=2000")
        text = add_cache_instrumentation(text)
    if gated:
        marker = "      taccept(noel,npt)=.true."
        if marker not in text:
            raise AssertionError("gate acceptance marker missing")
        text = text.replace(marker, "      taccept(noel,npt)=(tstd(noel,npt)<=stdcut)", 1)
    if pre_sdv_max is not None:
        # Cheap inference-before gate: skip all network/cache work for states
        # whose committed slip history exceeds the calibration threshold.
        decl = "      real(8), save :: cached_dstran(6)=0"
        if decl not in text:
            raise AssertionError("pre-gate declaration marker")
        text = text.replace(decl, decl + "\n      real(8), save :: presdvmax=1.d99", 1)
        envmark = "      call get_environment_variable('CP_CACHE_STALE_MODE',envvalue,status=ios)"
        if envmark not in text:
            raise AssertionError("pre-gate env marker")
        text = text.replace(envmark, "      call get_environment_variable('CP_PRE_SDV_MAX',envvalue,status=ios)\n      if(ios==0) read(envvalue,*,iostat=ios) presdvmax\n" + envmark, 1)
        xmarker = "      sg=statev_sigma_t(noel,npt,1:6);sdv=statev_gammasum_t(noel,npt,1:maxnslip)\n"
        if xmarker not in text:
            raise AssertionError("pre-gate call marker")
        preg = """      if(sum(abs(sdv))/dble(maxnslip)>presdvmax) then
      do m=1,nm;htrial(:,noel,npt,m)=hcommit(:,noel,npt,m);end do
      tvalid(noel,npt)=.true.;taccept(noel,npt)=.false.;tstd(noel,npt)=0.d0;tpred(noel,npt,:)=0.d0
      usepred=.false.;return
      end if
"""
        text = text.replace(xmarker, xmarker + preg, 1)
    (src / "online_predict.f").write_text(text, encoding="ascii", newline="\n")
    return src, tmp


def run(path_key: str, mode: str, alpha: float = 1.0, std_cutoff: float | None = None, label_suffix: str = "", pre_sdv_max: float | None = None, force_expert: str | None = None, asset_override: Path | None = None) -> dict[str, Any]:
    cfg = dict(PATHS[path_key])
    if force_expert is not None:
        cfg["expert"] = force_expert
    label = f"cal_{path_key}_{cfg['expert']}_{mode}{label_suffix}"
    work = ROOT / "temp_w15_newton" / label; src, tmp = source_for(cfg["expert"], work, gated=std_cutoff is not None, pre_sdv_max=pre_sdv_max)
    input_path = ROOT / cfg["input"]; shutil.copy2(input_path, src / "job.inp")
    evidence = W15 / "newton" / label
    if evidence.exists(): shutil.rmtree(evidence)
    evidence.mkdir(parents=True); log = evidence / "predict_log.csv"
    assets = asset_override if asset_override is not None else (INHERITED if cfg["expert"] == "inherited_single" else DISTILL5)
    env = os.environ.copy(); env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp), "CP_ASSET_DIR": str(assets), "CP_PREDICT_MODE": "record" if mode == "record" else "hybrid", "CP_PREDICT_LOG": str(log), "CP_PREDICT_ALPHA": str(alpha), "CP_PREDICT_STD_MAX": str(1.0e30 if std_cutoff is None else std_cutoff), "CP_PRE_SDV_MAX": str(1.0e30 if pre_sdv_max is None else pre_sdv_max), "CP_PREDICT_SILENT": "0", "CP_CACHE_STALE_MODE": "1", "CP_PREDICT_MIN_KINC": "1"})
    started = time.time()
    with (evidence / "console.log").open("wb") as h:
        res = subprocess.run([_abq(), f"job={label}", "input=job.inp", "user=onlineU.f", "cpus=1", "interactive"], cwd=src, env=env, stdout=h, stderr=subprocess.STDOUT)
    elapsed = time.time() - started; msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if res.returncode != 0 or not log.is_file() or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        # Preserve failure evidence as data, not a silently discarded run.
        fail = {"schema_version": "polycrystal_w15_real_newton_run_v1", "label": label, "path_key": path_key, "mode": mode, "expert": cfg["expert"], "success": False, "elapsed_wall_s": elapsed, "log_exists": log.is_file()}
        (evidence / "run_summary.json").write_text(json.dumps(fail, indent=2) + "\n"); return fail
    shutil.copy2(msg, evidence / "analysis.msg"); shutil.copy2(sta, evidence / "analysis.sta")
    frame = pd.read_csv(log); expected = cfg["increments"] * E * NIP
    if len(frame) != expected: raise AssertionError((label, len(frame), expected))
    used = frame.used.to_numpy(int)
    pred = {"rows": len(frame), "used_calls": int(used.sum()), "used_fraction": float(used.mean()), "local_newton_work_sum": int(frame.local_iters.sum()), "local_newton_work_mean": float(frame.local_iters.mean()), "local_newton_work_max": int(frame.local_iters.max()), "finite_prediction": bool(np.isfinite(frame[[f"delta{i}" for i in range(1, 7)]].to_numpy()).all())}
    with log.open("rb") as fs, gzip.open(evidence / "predict_log.csv.gz", "wb", compresslevel=6) as fd: shutil.copyfileobj(fs, fd, length=1024 * 1024)
    raw_hash = sha(log); log.unlink()
    # Extract final stress and compare to original calibration capture.
    final_csv = evidence / "final_stress_ip.csv"; extra = subprocess.run([_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(src / f"{label}.odb"), "--out", str(final_csv)], cwd=evidence, capture_output=True, text=True)
    if extra.returncode != 0 or not final_csv.is_file(): raise RuntimeError("W15 extraction failed")
    stress = pd.read_csv(final_csv).sort_values(["element", "ip"])[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    with h5py.File(ROOT / cfg["h5"], "r") as h: truth = h["trajectories"][cfg["tid"]]["truth_stress_global"][-1].astype(float)
    diff = stress - truth
    with final_csv.open("rb") as fs, gzip.open(evidence / "final_stress_ip.csv.gz", "wb", compresslevel=6) as fd: shutil.copyfileobj(fs, fd)
    final_csv.unlink()
    summary = {"schema_version": "polycrystal_w15_real_newton_run_v1", "label": label, "path_key": path_key, "mode": mode, "expert": cfg["expert"], "success": True, "elapsed_wall_including_compile_s": elapsed, "abaqus_solver_summary": parse_msg(msg), "prediction_and_local_newton": pred, "solution_check": {"max_abs_final_stress_vs_original_capture_MPa": float(np.max(np.abs(diff))), "rmse_final_MPa": float(np.sqrt(np.mean(diff * diff))), "within_1e_4_MPa": bool(np.max(np.abs(diff)) <= 1e-4)}, "logs": {"gzip_sha256": sha(evidence / "predict_log.csv.gz"), "raw_sha256": raw_hash, "raw_deleted": True}, "settings": {"alpha": alpha, "std_cutoff_MPa": std_cutoff, "gated": std_cutoff is not None, "pre_sdv_max": pre_sdv_max, "pre_inference_gate": pre_sdv_max is not None}, "scope": "calibration-only diagnostic; path label selects expert; no final or production speed claim"}
    (evidence / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n"); return summary


def run_off(path_key: str) -> dict[str, Any]:
    """Precompiled solver with predictor off for calibrated engineering baseline."""
    cfg = PATHS[path_key]; label = f"cal_{path_key}_off"; work = ROOT / "temp_w15_newton" / label
    if work.exists(): shutil.rmtree(work)
    src, tmp = work / "src", work / "tmp"; src.mkdir(parents=True); tmp.mkdir(parents=True)
    shutil.copy2(ROOT / cfg["input"], src / "job.inp")
    lib = ROOT / "experiments/online_consistent_v3/compiled_online"
    (src / "abaqus_v6.env").write_bytes(f'usub_lib_dir="{lib}"\n'.encode("ascii"))
    evidence = W15 / "newton" / label
    if evidence.exists(): shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    env = os.environ.copy(); env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    started = time.time()
    with (evidence / "console.log").open("wb") as h:
        res = subprocess.run([_abq(), f"job={label}", "input=job.inp", "cpus=1", "interactive"], cwd=src, env=env, stdout=h, stderr=subprocess.STDOUT)
    elapsed = time.time() - started; msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if res.returncode != 0 or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"): raise RuntimeError("W15 off failed")
    shutil.copy2(msg, evidence / "analysis.msg"); shutil.copy2(sta, evidence / "analysis.sta")
    summary = {"schema_version": "polycrystal_w15_real_newton_run_v1", "label": label, "path_key": path_key, "mode": "off", "expert": "off", "success": True, "elapsed_wall_including_compile_s": elapsed, "abaqus_solver_summary": parse_msg(msg), "prediction_and_local_newton": None, "scope": "calibration-only predictor-off baseline; no production repeated timing claim"}
    (evidence / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n"); return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("action", choices=["export", "run", "off"]); ap.add_argument("--path", choices=list(PATHS)); ap.add_argument("--mode", choices=["record", "hybrid"]); ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--std-cutoff", type=float); ap.add_argument("--pre-sdv-max", type=float); ap.add_argument("--suffix", default=""); args = ap.parse_args()
    if args.action == "export": print(json.dumps(export_distill5()))
    elif args.action == "off": print(json.dumps(run_off(args.path)))
    else: print(json.dumps(run(args.path, args.mode, args.alpha, args.std_cutoff, args.suffix, args.pre_sdv_max)))
