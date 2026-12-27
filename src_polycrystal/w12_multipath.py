"""W12 D09: complete four-family live accepted datasets for active roles."""

from __future__ import annotations

import argparse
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

from .w3_displacement import resolve_amplitudes as resolve_w5
from .w4_periodic import parse_periodic_deck, render_periodic_deck
from .w8_poly_capture import E, NIP, _abq, eng_rotate, hessian, sha, tensor_rotate

ROOT = Path(__file__).resolve().parents[1]
W12 = ROOT / "results/polycrystal_w12"
DATA = ROOT / "data_polycrystal_w12/multipath"
ROLES = {
    "PC-RVE-TRAIN-A-001": "train", "PC-RVE-TRAIN-A-002": "train", "PC-RVE-TRAIN-A-003": "validation",
    "PC-RVE-CALIBRATION-A-001": "calibration",
}
PATHS = {
    "compression": {"config": "configs/polycrystal_w5_uniaxial_periodic.json", "id": "W5_UNIAXIAL_COMPRESSION", "family": "uniaxial_macro_stress_compression"},
    "shear": {"config": "configs/polycrystal_w45_m04_periodic_paths.json", "id": "W45_PBC_SHEAR", "family": "shear"},
    "nonprop": {"config": "configs/polycrystal_w45_m04_periodic_paths.json", "id": "W45_PBC_NONPROP_CYCLE", "family": "nonproportional_cyclic"},
}


def slug(rve: str, path_key: str) -> str:
    return f"{rve}__{path_key}".replace("PC-RVE-", "").replace("-", "_")


def build_input(rve: str, path_key: str) -> dict[str, Any]:
    cfg = PATHS[path_key]
    proto = json.loads((ROOT / cfg["config"]).read_text(encoding="utf-8"))
    spec = dict(next(p for p in proto["paths"] if p["id"] == cfg["id"]))
    spec["resolution"] = 12
    amps = resolve_w5(proto)
    geometry = ROOT / "experiments/polycrystal_w8/geometry" / f"{rve}_C3D8.inp"
    text, topology = render_periodic_deck(geometry.read_text(encoding="ascii"), spec, amps)
    dest = ROOT / "experiments/polycrystal_w12/d09/inputs" / f"{rve}__{path_key}.inp"
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(text.encode("ascii"))
    parsed = parse_periodic_deck(text)
    expected_macro = 4 if cfg["config"].endswith("w5_uniaxial_periodic.json") else 9
    if len(parsed["macro_boundaries"]) != expected_macro or parsed["equations"] != topology["equation_count"]:
        raise AssertionError(("topology", rve, path_key))
    rec = {"rve_id": rve, "role": ROLES[rve], "path_key": path_key, "path_id": cfg["id"], "family": cfg["family"], "loaded_input": str(dest.relative_to(ROOT)).replace("\\", "/"), "input_sha256": sha(dest), "geometry_source": str(geometry.relative_to(ROOT)).replace("\\", "/"), "equations": parsed["equations"], **topology}
    return rec


def capture_and_convert(rve: str, path_key: str) -> dict[str, Any]:
    rec = build_input(rve, path_key); tag = slug(rve, path_key)
    work = ROOT / "temp_w12_capture" / tag; src, tmp = work / "src", work / "tmp"
    if src.exists(): shutil.rmtree(src)
    src.mkdir(parents=True); tmp.mkdir(parents=True, exist_ok=True)
    for item in (ROOT / "experiments/online_consistent_v3/capture_src").iterdir():
        if item.is_file(): shutil.copy2(item, src / item.name)
    cap = src / "online_capture.f"; original = cap.read_bytes()
    if original.count(b"cap_el=1000") != 1: raise AssertionError("capture sentinel")
    cap.write_bytes(original.replace(b"cap_el=1000", b"cap_el=2000"))
    shutil.copy2(ROOT / rec["loaded_input"], src / "job.inp")
    raw = W12 / "raw" / f"{tag}.csv"; raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists(): raw.unlink()
    evidence = W12 / "capture" / tag; evidence.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env["CP_CAPTURE_LOG"] = str(raw); env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    job = f"w12_{tag}"
    started = time.time()
    with (evidence / "console.log").open("wb") as handle:
        result = subprocess.run([_abq(), f"job={job}", "input=job.inp", "user=captureU.f", "cpus=1", "interactive"], cwd=src, env=env, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started; sta = src / f"{job}.sta"
    if result.returncode != 0 or not raw.is_file() or "COMPLETED SUCCESSFULLY" not in sta.read_text(errors="replace"): raise RuntimeError(f"capture failed {tag}")
    shutil.copy2(sta, evidence / "analysis.sta"); shutil.copy2(src / f"{job}.msg", evidence / "analysis.msg")
    status = {"rve_id": rve, "path_key": path_key, "job": job, "elapsed_wall_s": elapsed, "raw_bytes": raw.stat().st_size, "raw_sha256": sha(raw), "sta_sha256": sha(sta)}
    (evidence / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    # Convert dynamic accepted increment count.
    final_path = evidence / "final_stress_ip.csv"; odb = src / f"{job}.odb"
    extra = subprocess.run([_abq(), "python", str(ROOT / "src_polycrystal/extract_w8_final_stress.py"), "--odb", str(odb), "--out", str(final_path)], cwd=evidence, capture_output=True, text=True)
    (evidence / "extract_final.log").write_text((extra.stdout or "") + (extra.stderr or ""), encoding="utf-8")
    if extra.returncode != 0 or not final_path.is_file(): raise RuntimeError("extract failed")
    frame = pd.read_csv(raw, low_memory=False); underflow = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d{3})\s*$")
    for col in frame.columns:
        if col in {"kinc", "kstep", "noel", "npt"}: continue
        if frame[col].dtype == object or str(frame[col].dtype) == "string": frame[col] = frame[col].map(lambda s: float(s) if not isinstance(s, str) else float(s if "e" in s.lower() else underflow.sub(lambda m: m.group(1) + "e" + m.group(2), s)))
    tmax = int(frame.kinc.max()); expected = tmax * E * NIP
    if len(frame) != expected or not np.array_equal(frame.kinc.to_numpy(int), np.repeat(np.arange(1, tmax + 1), E * NIP)) or not np.array_equal(frame.noel.to_numpy(int), np.tile(np.repeat(np.arange(1, E + 1), NIP), tmax)) or not np.array_equal(frame.npt.to_numpy(int), np.tile(np.arange(1, NIP + 1), tmax * E)): raise AssertionError(("ordering", tag, len(frame), tmax))
    g = frame[[f"prev_gmat{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(tmax, E, NIP, 3, 3)
    prev = frame[[f"prev_sigma{i}" for i in range(1, 7)]].to_numpy(float).reshape(tmax, E, NIP, 6); dst = frame[[f"dstran{i}" for i in range(1, 7)]].to_numpy(float).reshape(tmax, E, NIP, 6); sdv = frame[[f"prev_sdv{i}" for i in range(1, 13)]].to_numpy(float).reshape(tmax, E, NIP, 12)
    f1 = frame[[f"dfgrd1_{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(tmax, E, NIP, 3, 3); h = hessian(f1); le = np.stack([h[..., 0, 0], h[..., 1, 1], h[..., 2, 2], 2 * h[..., 0, 1], 2 * h[..., 0, 2], 2 * h[..., 1, 2]], axis=-1)
    rawarr = np.concatenate([tensor_rotate(prev, g), eng_rotate(le, g), eng_rotate(dst, g), sdv], axis=-1).astype(np.float32)
    final = pd.read_csv(final_path).sort_values(["element", "ip"])
    if len(final) != E * NIP: raise AssertionError("final rows")
    truth = np.empty((tmax + 1, E, NIP, 6)); truth[0] = prev[0]; truth[1:tmax] = prev[1:]; truth[tmax] = final[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    prev_error = float(np.max(np.abs(prev - truth[:tmax])))
    if prev_error > 1e-6 or not (np.isfinite(rawarr).all() and np.isfinite(truth).all()): raise AssertionError(("closure", tag, prev_error))
    dglobal = truth[1:] - truth[:-1]; target = tensor_rotate(dglobal, g).astype(np.float32)
    dest = DATA / f"{rve}__{path_key}-accepted-v1.h5"; dest.parent.mkdir(parents=True, exist_ok=True); traj_id = f"{rve}__{path_key}"
    with h5py.File(dest, "w") as out:
        tr = out.create_group("trajectories").create_group(traj_id)
        tr.create_dataset("input_raw", data=rawarr, compression="gzip", compression_opts=4, chunks=(1, 64, 8, 30)); tr.create_dataset("target_raw", data=target, compression="gzip", compression_opts=4); tr.create_dataset("G", data=g.astype(np.float32)); tr.create_dataset("truth_stress_global", data=truth.astype(np.float32))
        tr.attrs["role"] = ROLES[rve]; tr.attrs["path_key"] = path_key; tr.attrs["path_id"] = rec["path_id"]; tr.attrs["family"] = rec["family"]; tr.attrs["elements"] = E; tr.attrs["ip_per_element"] = NIP; tr.attrs["accepted_increments"] = tmax
        out.attrs["schema_version"] = "polycrystal_live_accepted_v1"; out.attrs["producer"] = "w12_multipath.py"
    summary = {"schema_version": "polycrystal_w12_path_capture_v1", "rve_id": rve, "role": ROLES[rve], "path_key": path_key, "path_id": rec["path_id"], "family": rec["family"], "status": "accepted_live_capture_converted_to_hdf5", "hdf5": str(dest.relative_to(ROOT)).replace("\\", "/"), "hdf5_bytes": dest.stat().st_size, "hdf5_sha256": sha(dest), "shape": {"accepted_increments": tmax, "elements": E, "ip_per_element": NIP, "rows": expected}, "checks": {"all_finite": True, "previous_stress_vs_next_truth_max_abs_MPa": prev_error, "element_ip_order_verified": True}, "source": {"input_sha256": rec["input_sha256"], "raw_capture_sha256": sha(raw), "raw_bytes": raw.stat().st_size, "raw_deleted": True}, "target_global_increment_mean_MPa": [float(v) for v in dglobal.reshape(-1, 6).mean(0)], "target_global_increment_rms_MPa": [float(v) for v in np.sqrt(np.mean(dglobal.reshape(-1, 6) ** 2, axis=0))]}
    (evidence / "capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"); raw.unlink()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rve", required=True, choices=list(ROLES)); ap.add_argument("--path", required=True, choices=list(PATHS)); args = ap.parse_args()
    print(json.dumps(capture_and_convert(args.rve, args.path)))
