"""Capture the pre-reserved W9 confirmation RVE FINAL-A-002 with original Oxford."""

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

from .abaqus_export import build_voxel_mesh, write_abaqus_geometry_deck
from .candidate_matrix import generate_repaired_morphology
from .orientations import sample_uniform_so3
from .w3_displacement import resolve_amplitudes
from .w4_periodic import parse_periodic_deck, render_periodic_deck
from .w7_poly_capture import stress_mat  # noqa: F401  (ABI shared with tests)
from .w8_poly_capture import E, NIP, T, _abq, eng_rotate, hessian, sha, tensor_rotate

ROOT = Path(__file__).resolve().parents[1]
W9 = ROOT / "results/polycrystal_w9"
DATA = ROOT / "data_polycrystal_w9"
RVE = "PC-RVE-FINAL-A-002"


def protocol_row() -> dict[str, Any]:
    p = json.loads((W9 / "w9_optimization_protocol.json").read_text(encoding="utf-8"))
    if p["new_confirmation_rve"]["rve_id"] != RVE:
        raise AssertionError("unexpected confirmation RVE")
    return p["new_confirmation_rve"]


def build_input() -> dict[str, Any]:
    row = protocol_row()
    proto = json.loads((ROOT / "configs/polycrystal_w5_uniaxial_periodic.json").read_text(encoding="utf-8"))
    amps = resolve_amplitudes(proto)
    spec = dict(next(x for x in proto["paths"] if x["id"] == "W5_UNIAXIAL_TENSION"))
    spec["resolution"] = 12
    generated = generate_repaired_morphology(30, 12, int(row["morphology_seed"]))
    mesh = build_voxel_mesh(generated.morphology.labels)
    angles = sample_uniform_so3(30, int(row["orientation_seed"]))["angles_deg"]
    geometry = ROOT / "experiments/polycrystal_w9/inputs" / f"{RVE}_C3D8.inp"
    write_abaqus_geometry_deck(geometry, mesh, angles, rve_id=RVE, morph_seed=int(row["morphology_seed"]), orientation_seed=int(row["orientation_seed"]), material_id=11, orientation_name=f"w9_confirmation_{RVE}")
    text, topology = render_periodic_deck(geometry.read_text(encoding="ascii"), spec, amps)
    loaded = ROOT / "experiments/polycrystal_w9/inputs" / f"{RVE}__W5_UNIAXIAL_TENSION.inp"
    loaded.write_bytes(text.encode("ascii"))
    parsed = parse_periodic_deck(text)
    if len(parsed["macro_boundaries"]) != 4 or parsed["equations"] != 1407:
        raise AssertionError("W9 confirmation input topology")
    record = {
        "rve_id": RVE, "role": "untouched_confirmation", "geometry_deck": str(geometry.relative_to(ROOT)).replace("\\", "/"), "geometry_sha256": sha(geometry),
        "loaded_input": str(loaded.relative_to(ROOT)).replace("\\", "/"), "loaded_input_sha256": sha(loaded), "elements": E, "ip_per_element": NIP,
        "morphology_seed": int(row["morphology_seed"]), "orientation_seed": int(row["orientation_seed"]), "raw_extra_components": int(generated.raw_extra_components),
        "relocation_events": int(generated.relocation_events), "moved_voxels": int(generated.moved_voxels), "equations": parsed["equations"], **topology,
    }
    out = W9 / "generated_confirmation_input.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def capture() -> dict[str, Any]:
    generated = json.loads((W9 / "generated_confirmation_input.json").read_text(encoding="utf-8"))
    work = ROOT / "temp_w9_capture" / RVE
    src, tmp = work / "src", work / "tmp"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    tmp.mkdir(parents=True, exist_ok=True)
    template = ROOT / "experiments/online_consistent_v3/capture_src"
    for item in template.iterdir():
        if item.is_file():
            shutil.copy2(item, src / item.name)
    capture_module = src / "online_capture.f"
    original = capture_module.read_bytes()
    if original.count(b"cap_el=1000") != 1:
        raise AssertionError("capture sentinel")
    capture_module.write_bytes(original.replace(b"cap_el=1000", b"cap_el=2000"))
    shutil.copy2(ROOT / generated["loaded_input"], src / "job.inp")
    raw = W9 / "raw" / f"{RVE}.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists():
        raw.unlink()
    evidence = W9 / "capture" / RVE
    evidence.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CP_CAPTURE_LOG"] = str(raw)
    env["TMP"] = str(tmp); env["TEMP"] = str(tmp); env["TMPDIR"] = str(tmp)
    job = "w9_final_002_cap"
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={job}", "input=job.inp", "user=captureU.f", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    sta = src / f"{job}.sta"
    if result.returncode != 0 or not raw.is_file() or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError(f"W9 capture failed: {evidence}")
    shutil.copy2(sta, evidence / "analysis.sta")
    shutil.copy2(src / f"{job}.msg", evidence / "analysis.msg")
    status = {"rve_id": RVE, "job": job, "elapsed_wall_including_compile_s": elapsed, "raw_capture_bytes": raw.stat().st_size, "raw_capture_sha256": sha(raw), "sta_sha256": sha(sta)}
    (evidence / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    return status


def convert() -> dict[str, Any]:
    generated = json.loads((W9 / "generated_confirmation_input.json").read_text(encoding="utf-8"))
    evidence = W9 / "capture" / RVE
    raw_path = W9 / "raw" / f"{RVE}.csv"
    odb = ROOT / "temp_w9_capture" / RVE / "src/w9_final_002_cap.odb"
    final_path = evidence / "final_stress_ip.csv"
    cmd = [_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(odb), "--out", str(final_path)]
    extracted = subprocess.run(cmd, cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((extracted.stdout or "") + (extracted.stderr or ""), encoding="utf-8")
    if extracted.returncode != 0 or not final_path.is_file():
        raise RuntimeError("W9 final stress extraction failed")
    frame = pd.read_csv(raw_path, low_memory=False)
    underflow = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d{3})\s*$")
    for column in frame.columns:
        if column in {"kinc", "kstep", "noel", "npt"}:
            continue
        if frame[column].dtype == object or str(frame[column].dtype) == "string":
            frame[column] = frame[column].map(lambda s: float(s) if not isinstance(s, str) else float(s if "e" in s.lower() else underflow.sub(lambda m: m.group(1) + "e" + m.group(2), s)))
    rows = T * E * NIP
    if len(frame) != rows or not np.array_equal(frame.kinc.to_numpy(int), np.repeat(np.arange(1, T + 1), E * NIP)) or not np.array_equal(frame.noel.to_numpy(int), np.tile(np.repeat(np.arange(1, E + 1), NIP), T)) or not np.array_equal(frame.npt.to_numpy(int), np.tile(np.arange(1, NIP + 1), T * E)):
        raise AssertionError("W9 capture ordering")
    g = frame[[f"prev_gmat{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, E, NIP, 3, 3)
    prev = frame[[f"prev_sigma{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, E, NIP, 6)
    dst = frame[[f"dstran{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, E, NIP, 6)
    sdv = frame[[f"prev_sdv{i}" for i in range(1, 13)]].to_numpy(float).reshape(T, E, NIP, 12)
    f1 = frame[[f"dfgrd1_{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, E, NIP, 3, 3)
    h = hessian(f1)
    le = np.stack([h[..., 0, 0], h[..., 1, 1], h[..., 2, 2], 2 * h[..., 0, 1], 2 * h[..., 0, 2], 2 * h[..., 1, 2]], axis=-1)
    raw = np.concatenate([tensor_rotate(prev, g), eng_rotate(le, g), eng_rotate(dst, g), sdv], axis=-1).astype(np.float32)
    final = pd.read_csv(final_path).sort_values(["element", "ip"])
    if len(final) != E * NIP or not np.array_equal(final.element.to_numpy(int), np.repeat(np.arange(1, E + 1), NIP)) or not np.array_equal(final.ip.to_numpy(int), np.tile(np.arange(1, NIP + 1), E)):
        raise AssertionError("final stress ordering")
    truth = np.empty((T + 1, E, NIP, 6), dtype=np.float64)
    truth[0] = prev[0]; truth[1:T] = prev[1:]; truth[T] = final[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    prev_error = float(np.max(np.abs(prev - truth[:T])))
    if prev_error > 1e-6:
        raise AssertionError(f"prev mismatch {prev_error}")
    dglobal = truth[1:] - truth[:-1]
    target = tensor_rotate(dglobal, g).astype(np.float32)
    if not (np.isfinite(raw).all() and np.isfinite(target).all() and np.isfinite(g).all()):
        raise AssertionError("nonfinite W9 capture")
    dest = DATA / "final" / f"{RVE}-UNIAXIAL-accepted-v1.h5"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dest, "w") as handle:
        tr = handle.create_group("trajectories").create_group(RVE)
        tr.create_dataset("input_raw", data=raw, compression="gzip", compression_opts=4, chunks=(1, 64, 8, 30))
        tr.create_dataset("target_raw", data=target, compression="gzip", compression_opts=4)
        tr.create_dataset("G", data=g.astype(np.float32)); tr.create_dataset("truth_stress_global", data=truth.astype(np.float32))
        tr.attrs["role"] = "untouched_confirmation"; tr.attrs["family"] = "uniaxial_macro_stress_tension"; tr.attrs["elements"] = E; tr.attrs["ip_per_element"] = NIP; tr.attrs["accepted_increments"] = T
        tr.attrs["source_protocol_sha256"] = sha(W9 / "w9_optimization_protocol.json"); tr.attrs["source_raw_capture_sha256"] = sha(raw_path)
        handle.attrs["schema_version"] = "polycrystal_live_accepted_v1"; handle.attrs["producer"] = "w9_capture.py"
    summary = {
        "schema_version": "polycrystal_w9_confirmation_capture_v1", "rve_id": RVE, "role": "untouched_confirmation", "status": "accepted_live_capture_converted_to_hdf5",
        "hdf5": str(dest.relative_to(ROOT)).replace("\\", "/"), "hdf5_bytes": dest.stat().st_size, "hdf5_sha256": sha(dest),
        "shape": {"accepted_increments": T, "elements": E, "ip_per_element": NIP, "input_raw": [T, E, NIP, 30], "target_raw": [T, E, NIP, 6]},
        "checks": {"rows": rows, "all_finite": True, "previous_stress_vs_next_accepted_truth_max_abs_MPa": prev_error, "element_ip_order_verified": True},
        "source": {"raw_capture_sha256": sha(raw_path), "raw_capture_bytes": raw_path.stat().st_size, "raw_capture_deleted": True, "final_stress_csv_sha256": sha(final_path), "loaded_input_sha256": generated["loaded_input_sha256"]},
        "protocol_sha256": sha(W9 / "w9_optimization_protocol.json"),
    }
    (evidence / "capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    raw_path.unlink()
    return summary


if __name__ == "__main__":
    print(json.dumps({"input": build_input()["loaded_input_sha256"]}))
    print(json.dumps({"capture_bytes": capture()["raw_capture_bytes"]}))
    print(json.dumps({"hdf5": convert()["hdf5_bytes"]}))
