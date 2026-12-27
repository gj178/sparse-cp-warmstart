"""W9 inference-cost optimizations evaluated in real Abaqus Newton solves."""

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
import torch

from .w8_newton_eval import parse_msg
from .w8_poly_capture import E, NIP, T, _abq, sha

ROOT = Path(__file__).resolve().parents[1]
W9 = ROOT / "results/polycrystal_w9"
ASSETS_SINGLE = W9 / "assets/poly_gru_single_seed20261225"
TEMPLATE = ROOT / "experiments/online_consistent_v3/compiled_online"


def export_single() -> dict[str, Any]:
    """Freeze validation-best seed25 (selected before W9 final002 exists)."""
    ASSETS_SINGLE.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results/polycrystal_w8/assets/poly_gru_ensemble5/gru_model_1.bin"
    shutil.copy2(source, ASSETS_SINGLE / "gru_model_0.bin")
    shutil.copy2(ROOT / "results/polycrystal_w8/assets/poly_gru_ensemble5/residual_normalizer.bin", ASSETS_SINGLE / "residual_normalizer.bin")
    manifest = {
        "schema_version": "polycrystal_w9_optimized_assets_v1", "kind": "poly_gru_single",
        "selection": "seed20261225 was the lowest validation component-RMSE member (1.022352 MPa) before W9 confirmation data existed; no final002 tuning",
        "source_member_binary": str(source.relative_to(ROOT)).replace("\\", "/"), "source_member_sha256": sha(source),
        "gru_model_0_bin_sha256": sha(ASSETS_SINGLE / "gru_model_0.bin"), "residual_normalizer_bin_sha256": sha(ASSETS_SINGLE / "residual_normalizer.bin"),
    }
    (ASSETS_SINGLE / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def export_student(hidden: int) -> dict[str, Any]:
    source_model = ROOT / "models/polycrystal_w9" / f"compact_gru{hidden}_seed20261224/student.pt"
    obj = torch.load(source_model, map_location="cpu", weights_only=False)
    keys = ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "head.weight", "head.bias"]
    flat = np.concatenate([obj["state_dict"][k].detach().cpu().numpy().astype("<f8").ravel() for k in keys])
    expected = 3 * hidden * 30 + 3 * hidden * hidden + 3 * hidden + 3 * hidden + 6 * hidden + 6
    if flat.size != expected:
        raise AssertionError((flat.size, expected))
    out = W9 / "assets" / f"poly_compact_gru{hidden}_seed20261224"
    out.mkdir(parents=True, exist_ok=True)
    flat.tofile(out / "gru_model_0.bin")
    shutil.copy2(ROOT / "results/polycrystal_w8/assets/poly_gru_ensemble5/residual_normalizer.bin", out / "residual_normalizer.bin")
    manifest = {
        "schema_version": "polycrystal_w9_optimized_assets_v1", "kind": "distilled_compact_gru", "hidden": hidden, "seed": 20261224,
        "checkpoint": str(source_model.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": sha(source_model),
        "gru_model_0_bin_sha256": sha(out / "gru_model_0.bin"), "residual_normalizer_bin_sha256": sha(out / "residual_normalizer.bin"),
    }
    (out / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def grade_gru_source(original: str, h: int) -> str:
    """Resize the audited single-member GRU Fortran ABI from 64 to h units."""
    replacements = {
        "nm=1,ce=1000,ci=8,nh=64,nin=30": f"nm=1,ce=2000,ci=8,nh={h},nin=30",
        "wih(5760,nm),whh(12288,nm),bih(192,nm),bhh(192,nm),whead(384,nm)": f"wih({3*h*30},nm),whh({3*h*h},nm),bih({3*h},nm),bhh({3*h},nm),whead({6*h},nm)",
        "tmpw(18822)": f"tmpw({3*h*30+3*h*h+6*h+6*h+6})",
        "wn(192),r(nh),z(nh),nw(nh),v,hh(64)": f"wn({3*h}),r(nh),z(nh),nw(nh),v,hh(64)",
        "do i=1,192": f"do i=1,{3*h}",
        "do h=1,64": f"do h=1,{h}",
        "dot_product(whh((h-1)*64+1:h*64,m),hp)": f"dot_product(whh((h-1)*{h}+1:h*{h},m),hp)",
        "wn(64+h)+bhh(64+h,m)+dot_product(whh((64+h-1)*64+1:(64+h)*64,m),hp)": f"wn({h}+h)+bhh({h}+h,m)+dot_product(whh(({h}+h-1)*{h}+1:({h}+h)*{h},m),hp)",
        "wn(128+h)+r(h)*(bhh(128+h,m)+dot_product(whh((128+h-1)*64+1:(128+h)*64,m),hp))": f"wn({2*h}+h)+r(h)*(bhh({2*h}+h,m)+dot_product(whh(({2*h}+h-1)*{h}+1:({2*h}+h)*{h},m),hp))",
        "dot_product(whead((j-1)*64+1:j*64,m),hn)": f"dot_product(whead((j-1)*{h}+1:j*{h},m),hn)",
    }
    text = original
    for old, new in replacements.items():
        if old not in text:
            raise AssertionError(f"GRU sizing marker missing: {old}")
        text = text.replace(old, new)
    a, b, c = 3 * h * 30, 3 * h * h, 3 * h
    old_init = """      wih(:,m)=tmpw(1:5760);whh(:,m)=tmpw(5761:18048);bih(:,m)=tmpw(18049:18240)
      bhh(:,m)=tmpw(18241:18432);whead(:,m)=tmpw(18433:18816);bhead(:,m)=tmpw(18817:18822)"""
    p0 = 0
    slices = [f"tmpw({p0+1}:{p0+a})"]
    p0 += a; slices.append(f"tmpw({p0+1}:{p0+b})")
    p0 += b; slices.append(f"tmpw({p0+1}:{p0+c})")
    p0 += c; slices.append(f"tmpw({p0+1}:{p0+c})")
    p0 += c; slices.append(f"tmpw({p0+1}:{p0+6*h})")
    p0 += 6*h; slices.append(f"tmpw({p0+1}:{p0+6})")
    new_init = f"      wih(:,m)={slices[0]};whh(:,m)={slices[1]};bih(:,m)={slices[2]}\n      bhh(:,m)={slices[3]};whead(:,m)={slices[4]};bhead(:,m)={slices[5]}"
    if old_init not in text:
        raise AssertionError("GRU init slice marker")
    return text.replace(old_init, new_init, 1)


def add_cache_instrumentation(text: str) -> str:
    declaration = "      real(8), save :: cached_dstran(6)=0"
    add = """      logical, save :: cache_valid(ce,ci)=.false.
      real(8), save :: cache_x(30,ce,ci),cache_pred(6,ce,ci),cache_delta(6,nm,ce,ci),cache_std(ce,ci)
      integer, save :: cache_kinc(ce,ci)=-1,minkinc=1,cache_hits=0,cache_misses=0,cache_stale_mode=0
      logical, save :: printed_cache=.false."""
    if declaration not in text:
        raise AssertionError("cache declaration marker")
    text = text.replace(declaration, declaration + "\n" + add, 1)
    marker = "      if(omode==0) return"
    envread = """      call get_environment_variable('CP_PREDICT_MIN_KINC',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) minkinc
      call get_environment_variable('CP_CACHE_STALE_MODE',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) cache_stale_mode
      if(omode==0) return"""
    if marker not in text:
        raise AssertionError("mode marker")
    text = text.replace(marker, envread, 1)
    prev_reset = "      if(lastkinc(noel,npt)/=curkinc) then;lastkinc(noel,npt)=curkinc;iteracc(noel,npt)=0;end if"
    early = prev_reset + """
      if(curkinc<minkinc) return
      if(cache_stale_mode==1 .and. cache_valid(noel,npt) .and. cache_kinc(noel,npt)==curkinc) then
      sg=statev_sigma_t(noel,npt,1:6)
      pred=cache_pred(:,noel,npt);delta=cache_delta(:,:,noel,npt);mxstd=cache_std(noel,npt)
      cache_hits=cache_hits+1
      goto 620
      end if"""
    if prev_reset not in text:
        raise AssertionError("increment reset marker")
    text = text.replace(prev_reset, early, 1)
    xmarker = "      x(1:6)=(dev-mps)/sps;x(7:12)=(lecur-mle)/sle;x(13:18)=(dst-mdle)/sdle;x(19:30)=(sdv-msd)/ssd\n"
    cachecheck = """      if(curkinc<minkinc) return
      if(cache_valid(noel,npt) .and. cache_kinc(noel,npt)==curkinc) then
      if(cache_stale_mode==1 .or. all(x==cache_x(:,noel,npt))) then
      pred=cache_pred(:,noel,npt);delta=cache_delta(:,:,noel,npt);mxstd=cache_std(noel,npt)
      cache_hits=cache_hits+1
      goto 620
      end if
      end if
      cache_misses=cache_misses+1
"""
    if xmarker not in text:
        raise AssertionError("feature x marker")
    text = text.replace(xmarker, xmarker + cachecheck, 1)
    common = "      mxstd=maxval(stdv);spred=sg+alpha*pred"
    replacement = """      mxstd=maxval(stdv)
 620  continue
      spred=sg+alpha*pred"""
    if common not in text:
        raise AssertionError("std common marker")
    text = text.replace(common, replacement, 1)
    tvalid = "      tvalid(noel,npt)=.true.;tstd(noel,npt)=mxstd;tpred(noel,npt,:)=pred"
    stores = """      cache_valid(noel,npt)=.true.;cache_kinc(noel,npt)=curkinc
      cache_x(:,noel,npt)=x;cache_pred(:,noel,npt)=pred;cache_delta(:,:,noel,npt)=delta;cache_std(noel,npt)=mxstd
      tvalid(noel,npt)=.true.;tstd(noel,npt)=mxstd;tpred(noel,npt,:)=pred"""
    if tvalid not in text:
        raise AssertionError("valid store marker")
    text = text.replace(tvalid, stores, 1)
    close = "      close(u)\n      end subroutine\n      end module online_predict"
    stats = """      close(u)
      if(kinc>=25 .and. .not.printed_cache) then
      write(*,*) 'ONLINE_CACHE_STATS',cache_hits,cache_misses
      printed_cache=.true.
      end if
      end subroutine
      end module online_predict"""
    if close not in text:
        raise AssertionError("commit close marker")
    text = text.replace(close, stats, 1)
    silent_close = """      end do
      return
      end if
      inquire(file=trim(logname),exist=ex);u=878"""
    silent_stats = """      end do
      if(kinc>=25 .and. .not.printed_cache) then
      write(*,*) 'ONLINE_CACHE_STATS',cache_hits,cache_misses
      printed_cache=.true.
      end if
      return
      end if
      inquire(file=trim(logname),exist=ex);u=878"""
    if silent_close not in text:
        raise AssertionError("silent commit marker")
    return text.replace(silent_close, silent_stats, 1)


def prepare_source(work: Path, kind: str) -> Path:
    src, tmp = work / "src", work / "tmp"
    if work.exists():
        shutil.rmtree(work)
    src.mkdir(parents=True)
    tmp.mkdir(parents=True)
    for item in TEMPLATE.glob("*.f"):
        shutil.copy2(item, src / item.name)
    original = (TEMPLATE / "online_predict.f").read_text(encoding="ascii")
    if kind.startswith("student"):
        hidden = int(kind.split("student", 1)[1].split("_", 1)[0])
        generated = grade_gru_source(original, hidden)
    elif kind.startswith("single"):
        generated = original.replace("nm=1,ce=1000", "nm=1,ce=2000")
    elif kind.startswith("ensemble"):
        generated = original.replace("nm=1,ce=1000", "nm=5,ce=2000")
    else:
        raise ValueError(kind)
    if generated == original or "ce=2000" not in generated:
        raise AssertionError("capacity marker")
    if "cached" in kind:
        generated = add_cache_instrumentation(generated)
    (src / "online_predict.f").write_text(generated, encoding="ascii", newline="\n")
    return src


def parse_log(path: Path, min_kinc: int = 1) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = pd.read_csv(path)
    expected = (T - min_kinc + 1) * E * NIP
    if len(frame) != expected:
        raise AssertionError((len(frame), expected))
    used = frame.used.to_numpy(int)
    return {
        "rows": len(frame), "min_logged_increment": min_kinc, "used_calls": int(used.sum()), "accepted_by_gate": int(frame.accept.sum()),
        "used_fraction_of_logged": float(used.mean()), "local_newton_work_sum": int(frame.local_iters.sum()),
        "local_newton_work_mean": float(frame.local_iters.mean()), "local_newton_work_max": int(frame.local_iters.max()),
        "finite_prediction": bool(np.isfinite(frame[[f"delta{i}" for i in range(1, 7)]].to_numpy()).all()),
    }, frame


def run(kind: str, rve_role: str, label: str, alpha: float = 1.0, min_kinc: int = 1, stale_once: bool = False, silent: bool = False) -> dict[str, Any]:
    is_confirmation = rve_role == "confirm"
    if is_confirmation:
        rve_id = "PC-RVE-FINAL-A-002"
        input_path = ROOT / "experiments/polycrystal_w9/inputs" / f"{rve_id}__W5_UNIAXIAL_TENSION.inp"
        h5 = ROOT / "data_polycrystal_w9/final" / f"{rve_id}-UNIAXIAL-accepted-v1.h5"
    else:
        rve_id = {"calibration": "PC-RVE-CALIBRATION-A-001", "final001": "PC-RVE-FINAL-A-001"}[rve_role]
        input_path = ROOT / "experiments/polycrystal_w8/loaded_inputs" / f"{rve_id}__W5_UNIAXIAL_TENSION.inp"
        role_dir = "calibration" if rve_role == "calibration" else "final"
        h5 = ROOT / f"data_polycrystal_w8/{role_dir}" / f"{rve_id}-UNIAXIAL-accepted-v1.h5"
    work = ROOT / "temp_w9_online" / label
    evidence = W9 / "newton" / label
    if work.exists():
        shutil.rmtree(work)
    src = prepare_source(work, kind)
    tmp = work / "tmp"
    shutil.copy2(input_path, src / "job.inp")
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    log = evidence / "predict_log.csv"
    env = os.environ.copy()
    if kind.startswith("ensemble"):
        asset_dir = ROOT / "results/polycrystal_w8/assets/poly_gru_ensemble5"
    elif kind.startswith("student"):
        hidden = int(kind.split("student", 1)[1].split("_", 1)[0])
        asset_dir = W9 / "assets" / f"poly_compact_gru{hidden}_seed20261224"
    else:
        asset_dir = ASSETS_SINGLE
    env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp), "CP_ASSET_DIR": str(asset_dir), "CP_PREDICT_MODE": "hybrid", "CP_PREDICT_LOG": str(log), "CP_PREDICT_ALPHA": str(alpha), "CP_PREDICT_MIN_KINC": str(min_kinc), "CP_CACHE_STALE_MODE": "1" if stale_once else "0", "CP_PREDICT_SILENT": "1" if silent else "0"})
    if silent and log.exists():
        log.unlink()
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={label}", "input=job.inp", "user=onlineU.f", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if result.returncode != 0 or (not silent and not log.is_file()) or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError(f"W9 job failed: {evidence}")
    shutil.copy2(msg, evidence / "analysis.msg"); shutil.copy2(sta, evidence / "analysis.sta")
    pred = None
    raw_hash = None
    if not silent:
        pred, frame = parse_log(log, min_kinc)
    console_text = (evidence / "console.log").read_text(errors="replace")
    match = re.search(r"ONLINE_CACHE_STATS\s+(\d+)\s+(\d+)", console_text)
    cache = None
    if match:
        hits, misses = int(match.group(1)), int(match.group(2))
        cache = {"hits": hits, "misses": misses, "calls": hits + misses, "hit_fraction": hits / (hits + misses)}
    if not silent:
        with (log).open("rb") as source, gzip.open(evidence / "predict_log.csv.gz", "wb", compresslevel=6) as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        raw_hash = sha(log); log.unlink()
    final_csv = evidence / "final_stress_ip.csv"
    extraction = subprocess.run([_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(src / f"{label}.odb"), "--out", str(final_csv)], cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((extraction.stdout or "") + (extraction.stderr or ""), encoding="utf-8")
    if extraction.returncode != 0 or not final_csv.is_file():
        raise RuntimeError("W9 final stress extraction")
    stress = pd.read_csv(final_csv).sort_values(["element", "ip"])[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    with h5py.File(h5, "r") as handle:
        truth = handle["trajectories"][rve_id]["truth_stress_global"][-1].astype(float)
    diff = stress - truth
    with final_csv.open("rb") as source, gzip.open(evidence / "final_stress_ip.csv.gz", "wb", compresslevel=6) as destination:
        shutil.copyfileobj(source, destination)
    final_csv.unlink()
    summary = {
        "schema_version": "polycrystal_w9_real_newton_job_v1", "label": label, "kind": kind, "rve_role": rve_role, "rve_id": rve_id,
        "input": str(input_path.relative_to(ROOT)).replace("\\", "/"), "input_sha256": sha(input_path), "success": True,
        "abaqus_solver_summary": parse_msg(msg), "prediction_and_local_newton": pred,
        "settings": {"alpha": alpha, "min_kinc": min_kinc, "stale_once_per_increment": stale_once, "silent_production_mode": silent, "asset": str(asset_dir.relative_to(ROOT)).replace("\\", "/"), "asset_sha256": sha(asset_dir / "asset_manifest.json")},
        "cache_stats": cache, "process_wall_including_compile_s": elapsed,
        "logs": None if silent else {"predict_log_gzip_sha256": sha(evidence / "predict_log.csv.gz"), "raw_log_sha256": raw_hash, "raw_log_deleted": True},
        "solution_check": {"max_abs_final_stress_vs_original_abaqus_capture_MPa": float(np.max(np.abs(diff))), "rmse_final_stress_vs_original_abaqus_capture_MPa": float(np.sqrt(np.mean(diff * diff))), "within_1e_5_MPa": bool(np.max(np.abs(diff)) <= 1e-5)},
    }
    (evidence / "job_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def run_off_confirmation(label: str = "final002_off") -> dict[str, Any]:
    """Measure predictor-off baseline on A002; original capture is never overwritten."""
    rve_id = "PC-RVE-FINAL-A-002"
    input_path = ROOT / "experiments/polycrystal_w9/inputs" / f"{rve_id}__W5_UNIAXIAL_TENSION.inp"
    work = ROOT / "temp_w9_online" / label
    if work.exists():
        shutil.rmtree(work)
    src, tmp = work / "src", work / "tmp"
    src.mkdir(parents=True); tmp.mkdir(parents=True)
    shutil.copy2(input_path, src / "job.inp")
    lib = ROOT / "experiments/online_consistent_v3/compiled_online"
    (src / "abaqus_v6.env").write_bytes(f'usub_lib_dir="{lib}"\n'.encode("ascii"))
    evidence = W9 / "newton" / label
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    env = os.environ.copy(); env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={label}", "input=job.inp", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if result.returncode != 0 or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError(f"W9 off job failed: {evidence}")
    shutil.copy2(msg, evidence / "analysis.msg"); shutil.copy2(sta, evidence / "analysis.sta")
    final_csv = evidence / "final_stress_ip.csv"
    extraction = subprocess.run([_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(src / f"{label}.odb"), "--out", str(final_csv)], cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((extraction.stdout or "") + (extraction.stderr or ""), encoding="utf-8")
    if extraction.returncode != 0 or not final_csv.is_file():
        raise RuntimeError("W9 off final stress extraction")
    stress = pd.read_csv(final_csv).sort_values(["element", "ip"])[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    with h5py.File(ROOT / "data_polycrystal_w9/final" / f"{rve_id}-UNIAXIAL-accepted-v1.h5", "r") as handle:
        truth = handle["trajectories"][rve_id]["truth_stress_global"][-1].astype(float)
    diff = stress - truth
    with final_csv.open("rb") as source, gzip.open(evidence / "final_stress_ip.csv.gz", "wb", compresslevel=6) as destination:
        shutil.copyfileobj(source, destination)
    final_csv.unlink()
    summary = {
        "schema_version": "polycrystal_w9_real_newton_job_v1", "label": label, "kind": "off", "rve_role": "confirm", "rve_id": rve_id,
        "input": str(input_path.relative_to(ROOT)).replace("\\", "/"), "input_sha256": sha(input_path), "success": True,
        "abaqus_solver_summary": parse_msg(msg), "prediction_and_local_newton": None, "settings": {"predictor": "off", "silent": True},
        "cache_stats": None, "process_wall_including_compile_s": elapsed, "logs": None,
        "solution_check": {"max_abs_final_stress_vs_original_abaqus_capture_MPa": float(np.max(np.abs(diff))), "rmse_final_stress_vs_original_abaqus_capture_MPa": float(np.sqrt(np.mean(diff * diff))), "within_1e_5_MPa": bool(np.max(np.abs(diff)) <= 1e-5)},
    }
    (evidence / "job_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "export-student", "run", "off"])
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--kind", default="single")
    ap.add_argument("--rve", default="calibration", choices=["calibration", "final001", "confirm"])
    ap.add_argument("--label")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--min-kinc", type=int, default=1)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--silent", action="store_true")
    args = ap.parse_args()
    if args.action == "export":
        print(json.dumps(export_single()))
    elif args.action == "export-student":
        print(json.dumps(export_student(args.hidden)))
    elif args.action == "off":
        print(json.dumps(run_off_confirmation(args.label or "final002_off")))
    else:
        print(json.dumps(run(args.kind, args.rve, args.label or f"{args.rve}_{args.kind}", args.alpha, args.min_kinc, args.once, args.silent)))
