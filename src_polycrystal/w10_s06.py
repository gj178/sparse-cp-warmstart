"""S06: index-local online predictor state, fixed counters, and parallel checks."""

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

from .w8_newton_eval import parse_msg
from .w8_poly_capture import E, NIP, _abq, sha
from .w9_inference import ASSETS_SINGLE, TEMPLATE, add_cache_instrumentation, grade_gru_source, W9

ROOT = Path(__file__).resolve().parents[1]
W10 = ROOT / "results/polycrystal_w10"
ASSETS32 = W9 / "assets/poly_compact_gru32_seed20261224"


def production_source(original: str) -> str:
    """Build hidden32 cached predictor with no cross-element mutable context.

    Every mutable predictor/cache/iteration accumulator is indexed by (noel,npt).
    KINC and DSTRAN from the UMAT wrapper are stored in per-IP slots before the
    crystal solve; inner CP iterations receive noel,npt explicitly.  Global
    read-only weights may be shared by Abaqus worker threads.
    """
    text = add_cache_instrumentation(grade_gru_source(original, 32))
    # Remove global cumulative counters from exploratory W9 instrumentation.
    text = text.replace(
        "      integer, save :: cache_kinc(ce,ci)=-1,minkinc=1,cache_hits=0,cache_misses=0,cache_stale_mode=0\n      logical, save :: printed_cache=.false.",
        "      integer, save :: cache_kinc(ce,ci)=-1,minkinc=1,cache_stale_mode=0,last_commit_kinc=-1\n      integer(8), save :: cache_hit_count(ce,ci)=0,cache_miss_count(ce,ci)=0,accepted_states_total=0,accepted_work_total=0\n      logical, save :: printed_cache=.false.",
        1,
    )
    if "cache_hits=0" in text or "accepted_work_total=0" not in text:
        raise AssertionError("global cache counter replacement failed")
    text = text.replace("      real(8), save :: cached_dstran(6)=0\n", "      real(8), save :: cached_dstran(ce,ci,6)=0\n      integer, save :: call_kinc(ce,ci)=0\n", 1)
    text = text.replace("      integer, save :: lastkinc(ce,ci)=-1,iteracc(ce,ci)=0,curkinc=0,cur_el=1,cur_ip=1", "      integer, save :: lastkinc(ce,ci)=-1,iteracc(ce,ci)=0", 1)
    text = text.replace("integer :: i,j,k,h,row,m,last", "integer :: i,j,k,h,row,m,last,curkinc", 1)
    text = text.replace("cur_el=noel;cur_ip=npt", "curkinc=call_kinc(noel,npt)", 1)
    text = text.replace("dst=cached_dstran", "dst=cached_dstran(noel,npt,:)", 1)
    text = text.replace("cache_hits=cache_hits+1", "cache_hit_count(noel,npt)=cache_hit_count(noel,npt)+1")
    text = text.replace("cache_misses=cache_misses+1", "cache_miss_count(noel,npt)=cache_miss_count(noel,npt)+1")
    old_counters = """      if(kinc>=25 .and. .not.printed_cache) then
      write(*,*) 'ONLINE_CACHE_STATS',cache_hits,cache_misses
      printed_cache=.true.
      end if"""
    # Exploratory W9 emitted this block in both silent and non-silent commits.
    text = text.replace(old_counters, "")
    if "cache_hits" in text or "cache_misses" in text:
        raise AssertionError("removed global counter reference")
    # Replace context accessors and iteration accumulator with explicit index ABI.
    old_access = """      subroutine set_dstran(v);real(8),intent(in)::v(6);cached_dstran=v;end subroutine
      subroutine get_dstran(v);real(8),intent(out)::v(6);v=cached_dstran;end subroutine
      subroutine
     +set_call_context(kinc,v);integer,intent(in)::kinc;real(8),intent(in)::v(6);curkinc=kinc;cached_dstran=v;end
     +subroutine
      subroutine
     +online_add_iter(it);integer,intent(in)::it;if(omode==0)return;iteracc(cur_el,cur_ip)=iteracc(cur_el,cur_ip)+it;end
     +subroutine"""
    new_access = """      subroutine
     +set_call_context(noel,npt,kinc,v);integer,intent(in)::noel,npt,kinc;
     +real(8),intent(in)::v(6);call_kinc(noel,npt)=kinc;
     +cached_dstran(noel,npt,:)=v;end
     +subroutine
      subroutine
     +online_add_iter(noel,npt,it);integer,intent(in)::noel,npt,it;if(omode==0)return;iteracc(noel,npt)=iteracc(noel,npt)+it;end
     +subroutine"""
    if old_access not in text:
        raise AssertionError("accessor block marker")
    text = text.replace(old_access, new_access, 1)
    # Count accepted states/work at commit and emit one fixed-size line only.
    commit_head = """      integer::i,j,m,u,ios;logical::ex
      if(omode==0)return
      if(silent) then"""
    commit_new = """      integer::i,j,m,u,ios;logical::ex
      integer(8)::inc_work,inc_states,total_hits,total_misses
      if(omode==0)return
      if(kinc==last_commit_kinc) return
      last_commit_kinc=kinc
      inc_work=0;inc_states=0
      do i=1,ce
      do j=1,ci
      if(tvalid(i,j)) then;inc_states=inc_states+1;inc_work=inc_work+iteracc(i,j);end if
      end do
      end do
      accepted_states_total=accepted_states_total+inc_states
      accepted_work_total=accepted_work_total+inc_work
      if(kinc>=25 .and. .not.printed_cache) then
      total_hits=sum(cache_hit_count);total_misses=sum(cache_miss_count)
      write(*,'(A,5(1X,I0))')
     + 'ONLINE_FIXED_FINAL',accepted_states_total,accepted_work_total,
     + total_hits,total_misses,total_hits+total_misses
      printed_cache=.true.
      end if
      if(silent) then"""
    if commit_head not in text:
        raise AssertionError("commit head marker")
    text = text.replace(commit_head, commit_new, 1)
    return text


def patch_solver_sources(src: Path) -> None:
    """Change internal cpsolver/UMAT calls to pass element/IP context explicitly."""
    cpsolver = src / "cpsolver.f"
    text = cpsolver.read_text(encoding="ascii")
    call = "          call CP_Dunne(matid, phaid,"
    if text.count(call) != 1:
        raise AssertionError("CP_Dunne caller marker")
    text = text.replace(call, "          call CP_Dunne(noel, npt, matid, phaid,", 1)
    header = "      subroutine CP_Dunne(matid, phaid,"
    if text.count(header) != 1:
        raise AssertionError("CP_Dunne header marker")
    text = text.replace(header, "      subroutine CP_Dunne(noel, npt, matid, phaid,", 1)
    # Add declarations immediately after the implicit none nearest CP_Dunne.
    pos = text.index("      subroutine CP_Dunne(noel, npt, matid, phaid,")
    implicit = text.index("      implicit none", pos)
    text = text[: implicit + len("      implicit none")] + "\n      integer, intent(in) :: noel,npt" + text[implicit + len("      implicit none") :]
    if text.count("call online_add_iter(iter)") != 2 or text.count("call online_add_iter(iterinverse)") != 1:
        raise AssertionError("iteration call markers")
    text = text.replace("call online_add_iter(iter)", "call online_add_iter(noel,npt,iter)")
    text = text.replace("call online_add_iter(iterinverse)", "call online_add_iter(noel,npt,iterinverse)")
    cpsolver.write_text(text, encoding="ascii", newline="\n")
    # onlineU.f is the user subroutine supplied to Abaqus.  Patch both copies in
    # the copied source tree so static checks cannot find a stale old call.
    old = "call set_call_context(KINC,DSTRAN(1:6))"
    new = "call set_call_context(NOEL,NPT,KINC,DSTRAN(1:6))"
    for name in ("onlineU.f", "OXFORD-UMAT.f"):
        p = src / name
        if p.is_file():
            t = p.read_text(encoding="ascii")
            if old not in t:
                raise AssertionError(f"set_call_context marker missing: {name}")
            p.write_text(t.replace(old, new), encoding="ascii", newline="\n")


def build_source(work: Path) -> Path:
    src, tmp = work / "src", work / "tmp"
    if work.exists():
        shutil.rmtree(work)
    src.mkdir(parents=True); tmp.mkdir(parents=True)
    for item in TEMPLATE.glob("*.f"):
        shutil.copy2(item, src / item.name)
    original = (TEMPLATE / "online_predict.f").read_text(encoding="ascii")
    generated = production_source(original)
    (src / "online_predict.f").write_text(generated, encoding="ascii", newline="\n")
    patch_solver_sources(src)
    # Persist exact generated code as reviewable text outside ignored temp dirs.
    audit = W10 / "s06_generated"
    audit.mkdir(parents=True, exist_ok=True)
    for name in ("online_predict.f", "cpsolver.f", "onlineU.f"):
        shutil.copy2(src / name, audit / name)
    return src


def run(label: str, cpus: int) -> dict[str, Any]:
    rve_id = "PC-RVE-CALIBRATION-A-001"
    input_path = ROOT / "experiments/polycrystal_w8/loaded_inputs" / f"{rve_id}__W5_UNIAXIAL_TENSION.inp"
    work = ROOT / "temp_w10_s06" / label
    src = build_source(work)
    tmp = work / "tmp"
    shutil.copy2(input_path, src / "job.inp")
    evidence = W10 / "s06" / label
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    env = os.environ.copy()
    env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp), "CP_ASSET_DIR": str(ASSETS32), "CP_PREDICT_MODE": "hybrid", "CP_PREDICT_LOG": str(evidence / "unused.csv"), "CP_PREDICT_ALPHA": "1.0", "CP_PREDICT_MIN_KINC": "1", "CP_CACHE_STALE_MODE": "1", "CP_PREDICT_SILENT": "1"})
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={label}", "input=job.inp", "user=onlineU.f", f"cpus={cpus}", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    msg, sta = src / f"{label}.msg", src / f"{label}.sta"
    if result.returncode != 0 or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError(f"S06 job failed: {evidence}")
    shutil.copy2(msg, evidence / "analysis.msg"); shutil.copy2(sta, evidence / "analysis.sta")
    console = (evidence / "console.log").read_text(errors="replace")
    lines = re.findall(r"ONLINE_FIXED_FINAL\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", console)
    final_csv = evidence / "final_stress_ip.csv"
    extra = subprocess.run([_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(src / f"{label}.odb"), "--out", str(final_csv)], cwd=evidence, capture_output=True, text=True)
    if extra.returncode != 0 or not final_csv.is_file():
        raise RuntimeError("S06 final stress extraction")
    stress = pd.read_csv(final_csv).sort_values(["element", "ip"])[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    with h5py.File(ROOT / f"data_polycrystal_w8/calibration/{rve_id}-UNIAXIAL-accepted-v1.h5", "r") as handle:
        truth = handle["trajectories"][rve_id]["truth_stress_global"][-1].astype(float)
    diff = stress - truth
    with final_csv.open("rb") as fsrc, gzip.open(evidence / "final_stress_ip.csv.gz", "wb", compresslevel=6) as fdst:
        shutil.copyfileobj(fsrc, fdst)
    final_csv.unlink()
    summary = {
        "schema_version": "polycrystal_w10_s06_run_v1", "label": label, "cpus_requested": cpus, "success": True,
        "elapsed_wall_including_compile_s": elapsed,
        "abaqus_solver_summary": parse_msg(msg),
        "fixed_counter_lines": [{"accepted_states": int(a), "accepted_local_newton_work": int(b), "cache_hits": int(c), "cache_misses": int(d), "predictor_calls": int(e)} for a, b, c, d, e in lines],
        "solution_check": {"max_abs_final_stress_vs_original_capture_MPa": float(np.max(np.abs(diff))), "rmse_MPa": float(np.sqrt(np.mean(diff * diff))), "within_1e_5_MPa": bool(np.max(np.abs(diff)) <= 1e-5)},
        "source_hashes": {name: sha(W10 / "s06_generated" / name) for name in ("online_predict.f", "cpsolver.f", "onlineU.f")},
    }
    (evidence / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); ap.add_argument("--cpus", type=int, default=1)
    args = ap.parse_args()
    print(json.dumps(run(args.label, args.cpus)))
