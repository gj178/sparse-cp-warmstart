"""D09 start: capture a first non-tension accepted path (uniaxial compression)."""

from __future__ import annotations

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

from .w3_displacement import resolve_amplitudes
from .w4_periodic import parse_periodic_deck, render_periodic_deck
from .w8_poly_capture import E, NIP, T, _abq, eng_rotate, hessian, sha, tensor_rotate

ROOT = Path(__file__).resolve().parents[1]
W10 = ROOT / "results/polycrystal_w10"
RVE = "PC-RVE-TRAIN-A-001"
PATH_ID = "W5_UNIAXIAL_COMPRESSION"


def build_input() -> dict[str, Any]:
    proto = json.loads((ROOT / "configs/polycrystal_w5_uniaxial_periodic.json").read_text(encoding="utf-8"))
    spec = dict(next(p for p in proto["paths"] if p["id"] == PATH_ID))
    spec["resolution"] = 12
    geometry = ROOT / "experiments/polycrystal_w8/geometry" / f"{RVE}_C3D8.inp"
    text, topology = render_periodic_deck(geometry.read_text(encoding="ascii"), spec, resolve_amplitudes(proto))
    dest = ROOT / "experiments/polycrystal_w10/d09/inputs" / f"{RVE}__{PATH_ID}.inp"
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(text.encode("ascii"))
    parsed = parse_periodic_deck(text)
    if len(parsed["macro_boundaries"]) != 4 or parsed["equations"] != 1407:
        raise AssertionError("compression topology")
    rec = {"rve_id": RVE, "role": "train", "path_id": PATH_ID, "family": spec["family"], "loaded_input": str(dest.relative_to(ROOT)).replace("\\", "/"), "input_sha256": sha(dest), "geometry_source": str(geometry.relative_to(ROOT)).replace("\\", "/"), "equations": parsed["equations"], **topology, "status": "input_ready"}
    (W10 / "d09").mkdir(parents=True, exist_ok=True)
    (W10 / "d09/compression_input.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
    return rec


def capture() -> dict[str, Any]:
    rec = json.loads((W10 / "d09/compression_input.json").read_text())
    work = ROOT / "temp_w10_d09" / "compression"; src, tmp = work / "src", work / "tmp"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True); tmp.mkdir(parents=True, exist_ok=True)
    for item in (ROOT / "experiments/online_consistent_v3/capture_src").iterdir():
        if item.is_file():
            shutil.copy2(item, src / item.name)
    cap = src / "online_capture.f"; original = cap.read_bytes()
    if original.count(b"cap_el=1000") != 1:
        raise AssertionError("capture sentinel")
    cap.write_bytes(original.replace(b"cap_el=1000", b"cap_el=2000"))
    shutil.copy2(ROOT / rec["loaded_input"], src / "job.inp")
    raw = W10 / "d09/raw/compression.csv"; raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists():
        raw.unlink()
    evidence = W10 / "d09/capture"; evidence.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env["CP_CAPTURE_LOG"] = str(raw); env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    job = "w10_compression"
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={job}", "input=job.inp", "user=captureU.f", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    sta = src / f"{job}.sta"
    if result.returncode != 0 or not raw.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError("compression capture failed")
    shutil.copy2(sta, evidence / "analysis.sta"); shutil.copy2(src / f"{job}.msg", evidence / "analysis.msg")
    status = {"rve_id": RVE, "path_id": PATH_ID, "job": job, "elapsed_wall_s": elapsed, "raw_bytes": raw.stat().st_size, "raw_sha256": sha(raw), "sta_sha256": sha(sta)}
    (evidence / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    return status


def convert() -> dict[str, Any]:
    raw_path = W10 / "d09/raw/compression.csv"; evidence = W10 / "d09/capture"
    job, status = "w10_compression", json.loads((evidence / "run_status.json").read_text())
    odb = ROOT / "temp_w10_d09/compression/src" / f"{job}.odb"; final_path = evidence / "final_stress_ip.csv"
    extra = subprocess.run([_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(odb), "--out", str(final_path)], cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((extra.stdout or "") + (extra.stderr or ""), encoding="utf-8")
    if extra.returncode != 0 or not final_path.is_file():
        raise RuntimeError("compression final extraction")
    frame = pd.read_csv(raw_path, low_memory=False)
    underflow = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d{3})\s*$")
    for col in frame.columns:
        if col in {"kinc", "kstep", "noel", "npt"}:
            continue
        if frame[col].dtype == object or str(frame[col].dtype) == "string":
            frame[col] = frame[col].map(lambda s: float(s) if not isinstance(s, str) else float(s if "e" in s.lower() else underflow.sub(lambda m: m.group(1) + "e" + m.group(2), s)))
    rows = T * E * NIP
    if len(frame) != rows or not np.array_equal(frame.kinc.to_numpy(int), np.repeat(np.arange(1, T + 1), E * NIP)) or not np.array_equal(frame.noel.to_numpy(int), np.tile(np.repeat(np.arange(1, E + 1), NIP), T)) or not np.array_equal(frame.npt.to_numpy(int), np.tile(np.arange(1, NIP + 1), T * E)):
        raise AssertionError("compression ordering")
    g = frame[[f"prev_gmat{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, E, NIP, 3, 3)
    prev = frame[[f"prev_sigma{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, E, NIP, 6)
    dst = frame[[f"dstran{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, E, NIP, 6)
    sdv = frame[[f"prev_sdv{i}" for i in range(1, 13)]].to_numpy(float).reshape(T, E, NIP, 12)
    f1 = frame[[f"dfgrd1_{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, E, NIP, 3, 3)
    h = hessian(f1); le = np.stack([h[..., 0, 0], h[..., 1, 1], h[..., 2, 2], 2 * h[..., 0, 1], 2 * h[..., 0, 2], 2 * h[..., 1, 2]], axis=-1)
    raw = np.concatenate([tensor_rotate(prev, g), eng_rotate(le, g), eng_rotate(dst, g), sdv], axis=-1).astype(np.float32)
    final = pd.read_csv(final_path).sort_values(["element", "ip"])
    if len(final) != E * NIP or not np.array_equal(final.element.to_numpy(int), np.repeat(np.arange(1, E + 1), NIP)) or not np.array_equal(final.ip.to_numpy(int), np.tile(np.arange(1, NIP + 1), E)):
        raise AssertionError("final order")
    truth = np.empty((T + 1, E, NIP, 6)); truth[0] = prev[0]; truth[1:T] = prev[1:]; truth[T] = final[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    prev_error = float(np.max(np.abs(prev - truth[:T])))
    if prev_error > 1e-6:
        raise AssertionError(prev_error)
    dglobal = truth[1:] - truth[:-1]; target = tensor_rotate(dglobal, g).astype(np.float32)
    if not (np.isfinite(raw).all() and np.isfinite(target).all()): raise AssertionError("nonfinite compression")
    dest = ROOT / "data_polycrystal_w10/multipath" / f"{RVE}__{PATH_ID}-accepted-v1.h5"; dest.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dest, "w") as out:
        tr = out.create_group("trajectories").create_group(f"{RVE}__{PATH_ID}")
        tr.create_dataset("input_raw", data=raw, compression="gzip", compression_opts=4, chunks=(1, 64, 8, 30)); tr.create_dataset("target_raw", data=target, compression="gzip", compression_opts=4)
        tr.create_dataset("G", data=g.astype(np.float32)); tr.create_dataset("truth_stress_global", data=truth.astype(np.float32))
        tr.attrs["role"] = "train"; tr.attrs["family"] = "uniaxial_macro_stress_compression"; tr.attrs["elements"] = E; tr.attrs["ip_per_element"] = NIP; tr.attrs["accepted_increments"] = T
        out.attrs["schema_version"] = "polycrystal_live_accepted_v1"; out.attrs["producer"] = "w10_multipath.py"
    summary = {"schema_version": "polycrystal_w10_d09_path_capture_v1", "rve_id": RVE, "path_id": PATH_ID, "role": "train", "status": "accepted_live_capture_converted_to_hdf5", "hdf5": str(dest.relative_to(ROOT)).replace("\\", "/"), "hdf5_bytes": dest.stat().st_size, "hdf5_sha256": sha(dest), "shape": {"accepted_increments": T, "elements": E, "ip_per_element": NIP}, "checks": {"rows": rows, "all_finite": True, "previous_stress_vs_next_accepted_truth_max_abs_MPa": prev_error}, "source": {"raw_capture_sha256": sha(raw_path), "raw_deleted_after_conversion": True, "final_stress_csv_sha256": sha(final_path)}, "target_component_rms_MPa": [float(x) for x in np.sqrt(np.mean(dglobal.reshape(-1, 6) ** 2, axis=0))], "scope": "First non-tension D09 path; shear/nonproportional and remaining RVE roles are W12 work."}
    (evidence / "capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"); raw_path.unlink()
    return summary


if __name__ == "__main__":
    print(json.dumps({"input": build_input()["input_sha256"]}))
    print(json.dumps({"capture_bytes": capture()["raw_bytes"]}))
    print(json.dumps({"hdf5": convert()["hdf5_bytes"]}))
