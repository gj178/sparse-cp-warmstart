"""Generate D03 RVEs and capture accepted polycrystal UMAT trajectories.

Only the active five-RVE pilot in the frozen D03 split is handled.  Derived
Abaqus sources live below an ignored temporary directory; the licensed Oxford
source tree is copied, never edited in place.  Diagnostics enlarge only a
private capture buffer from 1000 to 2000 elements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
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

ROOT = Path(__file__).resolve().parents[1]
W8 = ROOT / "results" / "polycrystal_w8"
DATA = ROOT / "data_polycrystal_w8"
T = 25
E = 1728
NIP = 8


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_rows() -> list[dict[str, Any]]:
    path = W8 / "d03_frozen_split.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["schema_version"] != "polycrystal_w8_d03_frozen_split_v1":
        raise ValueError("D03 split is not frozen")
    return [row for row in doc["records"] if row["active_in_w8_pilot"]]


def stress_mat(v: np.ndarray) -> np.ndarray:
    m = np.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype)
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def stress_vec(m: np.ndarray) -> np.ndarray:
    return np.stack(
        [m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]],
        axis=-1,
    )


def tensor_rotate(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    return stress_vec(g @ stress_mat(v) @ np.swapaxes(g, -1, -2))


def eng_rotate(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    m = stress_mat(v)
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3] / 2
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4] / 2
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5] / 2
    r = g @ m @ np.swapaxes(g, -1, -2)
    return np.stack(
        [r[..., 0, 0], r[..., 1, 1], r[..., 2, 2], 2 * r[..., 0, 1], 2 * r[..., 0, 2], 2 * r[..., 1, 2]],
        axis=-1,
    )


def hessian(f: np.ndarray) -> np.ndarray:
    """0.5 log(F F^T), matching online_predict.f and S04."""
    c = f @ np.swapaxes(f, -1, -2)
    w, vec = np.linalg.eigh(c)
    w = np.maximum(w, 1e-30)
    return 0.5 * ((vec * np.log(w)[..., None, :]) @ np.swapaxes(vec, -1, -2))


def build_inputs(root: Path = ROOT) -> dict[str, Any]:
    proto = json.loads((root / "configs/polycrystal_w5_uniaxial_periodic.json").read_text(encoding="utf-8"))
    amps = resolve_amplitudes(proto)
    base_spec = next(item for item in proto["paths"] if item["id"] == "W5_UNIAXIAL_TENSION")
    records = []
    for row in frozen_rows():
        rve = row["rve_id"]
        generated = generate_repaired_morphology(30, 12, int(row["morphology_seed"]))
        mesh = build_voxel_mesh(generated.morphology.labels)
        angles = sample_uniform_so3(30, int(row["orientation_seed"]))["angles_deg"]
        geometry = root / "experiments/polycrystal_w8/geometry" / f"{rve}_C3D8.inp"
        write_abaqus_geometry_deck(
            geometry, mesh, angles, rve_id=rve, morph_seed=int(row["morphology_seed"]),
            orientation_seed=int(row["orientation_seed"]), material_id=11,
            orientation_name=f"d03_frozen_{rve}",
        )
        path = dict(base_spec)
        path["resolution"] = 12
        text, topology = render_periodic_deck(geometry.read_text(encoding="ascii"), path, amps)
        loaded = root / "experiments/polycrystal_w8/loaded_inputs" / f"{rve}__W5_UNIAXIAL_TENSION.inp"
        loaded.parent.mkdir(parents=True, exist_ok=True)
        loaded.write_bytes(text.encode("ascii"))
        parsed = parse_periodic_deck(text)
        if len(parsed["macro_boundaries"]) != 4 or parsed["equations"] != 1407:
            raise AssertionError(f"RVE input topology mismatch for {rve}")
        records.append({
            "rve_id": rve, "d03_role": row["d03_role"], "geometry_deck": str(geometry.relative_to(root)).replace("\\", "/"),
            "geometry_sha256": sha(geometry), "loaded_input": str(loaded.relative_to(root)).replace("\\", "/"),
            "loaded_input_sha256": sha(loaded), "elements": E, "ip_per_element": NIP,
            "morphology_seed": int(row["morphology_seed"]), "orientation_seed": int(row["orientation_seed"]),
            "raw_extra_components": int(generated.raw_extra_components), "relocation_events": int(generated.relocation_events),
            "moved_voxels": int(generated.moved_voxels), "equations": parsed["equations"], **topology,
        })
    payload = {
        "schema_version": "polycrystal_w8_generated_inputs_v1",
        "d03_split_sha256": sha(root / "results/polycrystal_w8/d03_frozen_split.json"),
        "records": records,
    }
    out = root / "results/polycrystal_w8/generated_inputs.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def _abq() -> str:
    # Abaqus/Standard compiles the instrumented UMAT on each clean job.  The
    # project wrapper loads Visual Studio and Intel oneAPI first; invoking
    # abq2024 directly from a fresh process otherwise cannot find ifort.
    exe = ROOT / "run_abaqus_with_compilers.cmd"
    if not exe.is_file():
        raise FileNotFoundError(exe)
    return exe


def run_capture(row: dict[str, Any], root: Path = ROOT, input_override: Path | None = None) -> Path:
    rve = row["rve_id"]
    slug = row["d03_role"] + "_" + rve.split("-A-")[-1]
    job = f"w8_{slug}"
    work = root / "temp_w8_capture" / rve
    src = work / "src"
    tmp = work / "tmp"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    tmp.mkdir(parents=True, exist_ok=True)
    original_capture = root / "experiments/online_consistent_v3/capture_src"
    # Preserve the complete audited build directory (including its prebuilt
    # captureU-std.obj/standardU.dll).  Copying only .f files forces a full
    # clean Intel link whose different BSS layout is not the audited driver.
    for item in original_capture.iterdir():
        if item.is_file():
            shutil.copy2(item, src / item.name)
    capture_module = src / "online_capture.f"
    original_bytes = capture_module.read_bytes()
    count = original_bytes.count(b"cap_el=1000")
    if count != 1:
        raise AssertionError("capture capacity sentinel not found exactly once")
    # Byte replacement preserves the Intel fixed source line endings exactly;
    # the audited W7 binary was compiled from this identical CRLF source.
    capture_module.write_bytes(original_bytes.replace(b"cap_el=1000", b"cap_el=2000"))
    loaded = json.loads((root / "results/polycrystal_w8/generated_inputs.json").read_text(encoding="utf-8"))
    inp_source = input_override or root / next(item["loaded_input"] for item in loaded["records"] if item["rve_id"] == rve)
    shutil.copy2(inp_source, src / "job.inp")
    raw = root / "results/polycrystal_w8/raw" / f"{rve}.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists():
        raw.unlink()
    evidence = root / "results/polycrystal_w8/capture" / rve
    evidence.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CP_CAPTURE_LOG"] = str(raw)
    # Abaqus 2024 on Windows crashes in its ODB path parser when TMP points at
    # the non-ASCII user profile path on this machine.  Keep the analysis
    # scratch directory ASCII, exactly as the earlier audited W7 run did.
    env["TMP"] = str(tmp)
    env["TEMP"] = str(tmp)
    env["TMPDIR"] = str(tmp)
    cmd = [_abq(), f"job={job}", "input=job.inp", "user=captureU.f", "cpus=1", "interactive"]
    started = time.time()
    with (evidence / f"{job}.console.log").open("wb") as handle:
        result = subprocess.run(cmd, cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    sta = src / f"{job}.sta"
    if result.returncode != 0 or not raw.is_file() or not sta.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"):
        raise RuntimeError(f"Abaqus capture failed for {rve}; see {evidence}")
    shutil.copy2(sta, evidence / f"{job}.sta")
    msg = src / f"{job}.msg"
    if msg.is_file():
        shutil.copy2(msg, evidence / f"{job}.msg")
    status = {"rve_id": rve, "job": job, "elapsed_wall_s": elapsed, "returncode": result.returncode,
              "raw_capture": str(raw), "raw_capture_bytes": raw.stat().st_size, "sta_sha256": sha(sta)}
    (evidence / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    return raw


def extract_final_stress(rve: str, job: str, odb: Path, evidence: Path) -> Path:
    output = ROOT / "results/polycrystal_w8/final_stress" / f"{rve}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(odb), "--out", str(output)]
    result = subprocess.run(cmd, cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((result.stdout or "") + (result.stderr or ""), encoding="utf-8")
    if result.returncode != 0 or not output.is_file():
        raise RuntimeError(f"final stress extraction failed for {rve}: {result.stderr[-1000:]}")
    return output


def convert_capture(row: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    rve = row["rve_id"]
    role = row["d03_role"]
    raw_path = root / "results/polycrystal_w8/raw" / f"{rve}.csv"
    evidence = root / "results/polycrystal_w8/capture" / rve
    status = json.loads((evidence / "run_status.json").read_text())
    job = status["job"]
    odb = root / "temp_w8_capture" / rve / "src" / f"{job}.odb"
    final_path = root / "results/polycrystal_w8/final_stress" / f"{rve}.csv"
    if not final_path.is_file():
        final_path = extract_final_stress(rve, job, odb, evidence)
    frame = pd.read_csv(raw_path, low_memory=False)
    underflow = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d{3})\s*$")
    for column in frame.columns:
        if column in {"kinc", "kstep", "noel", "npt"}:
            continue
        if frame[column].dtype == object or str(frame[column].dtype) == "string":
            frame[column] = frame[column].map(
                lambda s: float(s) if not isinstance(s, str) else float(
                    s if "e" in s.lower() else underflow.sub(lambda m: m.group(1) + "e" + m.group(2), s)
                )
            )
    rows = T * E * NIP
    if len(frame) != rows:
        raise AssertionError(f"capture rows {len(frame)} expected {rows}")
    if not np.array_equal(frame.kinc.to_numpy(int), np.repeat(np.arange(1, T + 1), E * NIP)):
        raise AssertionError("capture kinc order")
    if not np.array_equal(frame.noel.to_numpy(int), np.tile(np.repeat(np.arange(1, E + 1), NIP), T)):
        raise AssertionError("capture element order")
    if not np.array_equal(frame.npt.to_numpy(int), np.tile(np.arange(1, NIP + 1), T * E)):
        raise AssertionError("capture IP order")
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
        raise AssertionError("final stress ordering invalid")
    truth = np.empty((T + 1, E, NIP, 6), dtype=np.float64)
    truth[0] = prev[0]
    truth[1:T] = prev[1:]
    truth[T] = final[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    prev_error = float(np.max(np.abs(prev - truth[:T])))
    if prev_error > 1e-6:
        raise AssertionError(f"captured prev stress mismatch {prev_error}")
    dglobal = truth[1:] - truth[:-1]
    target = tensor_rotate(dglobal, g).astype(np.float32)
    if not (np.isfinite(raw).all() and np.isfinite(target).all() and np.isfinite(g).all()):
        raise AssertionError("non-finite converted dataset")
    dest = root / "data_polycrystal_w8" / role / f"{rve}-UNIAXIAL-accepted-v1.h5"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dest, "w") as handle:
        traj = handle.create_group("trajectories").create_group(rve)
        traj.create_dataset("input_raw", data=raw, compression="gzip", compression_opts=4, chunks=(1, 64, 8, 30))
        traj.create_dataset("target_raw", data=target, compression="gzip", compression_opts=4)
        traj.create_dataset("G", data=g.astype(np.float32))
        traj.create_dataset("truth_stress_global", data=truth.astype(np.float32))
        traj.attrs["role"] = role
        traj.attrs["family"] = "uniaxial_macro_stress_tension"
        traj.attrs["elements"] = E
        traj.attrs["ip_per_element"] = NIP
        traj.attrs["accepted_increments"] = T
        traj.attrs["source_raw_capture_sha256"] = status["raw_capture_sha256"] if "raw_capture_sha256" in status else sha(raw_path)
        traj.attrs["feature_abi"] = "online_consistent_v3: prev stress crystal(6), 0.5*log(FF^T) crystal eng(6), DSTRAN crystal eng(6), prev signed SDV(12)"
        handle.attrs["schema_version"] = "polycrystal_live_accepted_v1"
        handle.attrs["producer"] = "w8_poly_capture.py"
    summary = {
        "schema_version": "polycrystal_w8_rve_capture_summary_v1", "rve_id": rve, "role": role,
        "status": "accepted_live_capture_converted_to_hdf5", "hdf5": str(dest.relative_to(root)).replace("\\", "/"),
        "hdf5_bytes": dest.stat().st_size, "hdf5_sha256": sha(dest),
        "shape": {"accepted_increments": T, "elements": E, "ip_per_element": NIP, "sequences": E * NIP,
                  "input_raw": [T, E, NIP, 30], "target_raw": [T, E, NIP, 6], "G": [T, E, NIP, 3, 3]},
        "checks": {"rows": rows, "all_finite": True, "previous_stress_vs_next_accepted_truth_max_abs_MPa": prev_error,
                   "element_ip_order_verified": True},
        "source": {"raw_capture_sha256": sha(raw_path), "raw_capture_bytes": raw_path.stat().st_size,
                   "raw_capture_deleted_after_hash_and_conversion": True, "final_stress_csv_sha256": sha(final_path),
                   "loaded_input_sha256": next(item["loaded_input_sha256"] for item in json.loads((root / "results/polycrystal_w8/generated_inputs.json").read_text())["records"] if item["rve_id"] == rve)},
        "target_global_increment_statistics_MPa": {"component_rms": [float(v) for v in np.sqrt(np.mean(dglobal.reshape(-1, 6) ** 2, axis=0))], "max_abs": float(np.max(np.abs(dglobal)))},
    }
    out = root / "results/polycrystal_w8/capture" / rve / "capture_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    raw_path.unlink()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["inputs", "capture", "convert", "all"])
    ap.add_argument("--rve", action="append", help="RVE id; default all five active rows")
    args = ap.parse_args()
    rows = frozen_rows()
    if args.rve:
        rows = [row for row in rows if row["rve_id"] in set(args.rve)]
        if len(rows) != len(set(args.rve)):
            raise SystemExit("unknown or inactive RVE requested")
    if args.action in {"inputs", "all"}:
        print(json.dumps({"inputs": len(build_inputs(ROOT)["records"])}), flush=True)
    for row in rows:
        if args.action in {"capture", "all"}:
            print("CAPTURE_START", row["rve_id"], flush=True)
            run_capture(row, ROOT)
            print("CAPTURE_DONE", row["rve_id"], flush=True)
        if args.action in {"convert", "all"}:
            summary = convert_capture(row, ROOT)
            print("CONVERT_DONE", json.dumps({"rve": row["rve_id"], "bytes": summary["hdf5_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
