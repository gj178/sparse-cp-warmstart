"""Convert W7 accepted UMAT development capture to typed polycrystal HDF5."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stress_mat(v):
    m = np.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype)
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def stress_vec(m):
    return np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]], axis=-1)


def tensor_rotate(v, G):
    return stress_vec(G @ stress_mat(v) @ np.swapaxes(G, -1, -2))


def eng_rotate(v, G):
    m = stress_mat(v)
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3] / 2
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4] / 2
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5] / 2
    r = G @ m @ np.swapaxes(G, -1, -2)
    return np.stack([r[..., 0, 0], r[..., 1, 1], r[..., 2, 2], 2 * r[..., 0, 1], 2 * r[..., 0, 2], 2 * r[..., 1, 2]], axis=-1)


def hessian(F):
    C = F @ np.swapaxes(F, -1, -2)
    w, vec = np.linalg.eigh(C)
    w = np.maximum(w, 1e-30)
    # Fortran computes 0.5*log(F F^T); the factor was missing in an earlier
    # diagnostic preprocess path and is essential for online-consistent Hencky
    # features.
    return 0.5 * ((vec * np.log(w)[..., None, :]) @ np.swapaxes(vec, -1, -2))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / "polycrystal_w7"
    raw_path = out / "dev_capture.csv"
    target_h5 = root / "data_polycrystal_w7" / "development" / "DEV-R0-UNIAXIAL-accepted-v1.h5"
    target_h5.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(raw_path, low_memory=False)
    underflow = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d{3})\s*$")
    for column in frame.columns:
        if column in {"kinc", "kstep", "noel", "npt"}:
            continue
        if frame[column].dtype == object or str(frame[column].dtype) == "string":
            frame[column] = frame[column].map(lambda s: float(s) if not isinstance(s, str) else float(s if "e" in s.lower() else underflow.sub(lambda m: m.group(1) + "e" + m.group(2), s)))
    T, E, NIP = 25, 1728, 8
    rows = T * E * NIP
    if len(frame) != rows:
        raise AssertionError(f"capture rows {len(frame)} expected {rows}")
    if not np.array_equal(frame.kinc.to_numpy(int), np.repeat(np.arange(1, T + 1), E * NIP)):
        raise AssertionError("capture kinc ordering invalid")
    if not np.array_equal(frame.noel.to_numpy(int), np.tile(np.repeat(np.arange(1, E + 1), NIP), T)):
        raise AssertionError("capture element ordering invalid")
    if not np.array_equal(frame.npt.to_numpy(int), np.tile(np.arange(1, NIP + 1), T * E)):
        raise AssertionError("capture IP ordering invalid")
    G = frame[[f"prev_gmat{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, E, NIP, 3, 3)
    prev = frame[[f"prev_sigma{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, E, NIP, 6)
    dst = frame[[f"dstran{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, E, NIP, 6)
    sdv = frame[[f"prev_sdv{i}" for i in range(1, 13)]].to_numpy(float).reshape(T, E, NIP, 12)
    F1 = frame[[f"dfgrd1_{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, E, NIP, 3, 3)
    H = hessian(F1)
    le = np.stack([H[..., 0, 0], H[..., 1, 1], H[..., 2, 2], 2 * H[..., 0, 1], 2 * H[..., 0, 2], 2 * H[..., 1, 2]], axis=-1)
    raw = np.concatenate([tensor_rotate(prev, G), eng_rotate(le, G), eng_rotate(dst, G), sdv], axis=-1).astype(np.float32)
    final = pd.read_csv(out / "final_stress_ip.csv").sort_values(["element", "ip"])
    if len(final) != E * NIP or not np.array_equal(final.element.to_numpy(int), np.repeat(np.arange(1, E + 1), NIP)) or not np.array_equal(final.ip.to_numpy(int), np.tile(np.arange(1, NIP + 1), E)):
        raise AssertionError("final stress map ordering invalid")
    truth = np.empty((T + 1, E, NIP, 6), dtype=np.float64)
    truth[0] = prev[0]
    truth[1:T] = prev[1:]
    truth[T] = final[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(E, NIP, 6)
    # At each accepted increment t, stress before solve equals the previous accepted truth.
    max_prev_error = float(np.max(np.abs(prev - truth[:T])))
    if max_prev_error > 1e-6:
        raise AssertionError(f"captured prev stress mismatch {max_prev_error}")
    dglobal = truth[1:] - truth[:-1]
    target = tensor_rotate(dglobal, G).astype(np.float32)
    if not (np.isfinite(raw).all() and np.isfinite(target).all() and np.isfinite(G).all()):
        raise AssertionError("nonfinite converted dataset")
    with h5py.File(target_h5, "w") as h:
        traj = h.create_group("trajectories").create_group("DEV-R0-UNIAXIAL")
        traj.create_dataset("input_raw", data=raw, compression="gzip", compression_opts=4, chunks=(1, 64, 8, 30))
        traj.create_dataset("target_raw", data=target, compression="gzip", compression_opts=4)
        traj.create_dataset("G", data=G.astype(np.float32))
        traj.create_dataset("truth_stress_global", data=truth.astype(np.float32))
        traj.attrs["role"] = "development"
        traj.attrs["family"] = "uniaxial_macro_stress_tension"
        traj.attrs["elements"] = E
        traj.attrs["ip_per_element"] = NIP
        traj.attrs["accepted_increments"] = T
        traj.attrs["source_raw_capture_sha256"] = sha(raw_path)
        traj.attrs["feature_abi"] = "online_consistent_v3: prev stress crystal(6), Hencky crystal eng(6), DSTRAN crystal eng(6), prev signed SDV(12)"
        h.attrs["schema_version"] = "polycrystal_live_accepted_v1"
        h.attrs["producer"] = "w7_poly_capture.py"
    normalizer = json.loads((root / "data_processed" / "online_v3" / "normalizer_v3.json").read_text())
    tm = np.asarray(normalizer["input_mean"], dtype=np.float64)
    ts = np.asarray(normalizer["input_scale"], dtype=np.float64)
    flat = raw.reshape(-1, 30).astype(np.float64)
    pm = flat.mean(0)
    ps = flat.std(0)
    shift = (pm - tm) / ts
    names = [f"prev_stress_{i}" for i in range(1, 7)] + [f"hencky_eng_{i}" for i in range(1, 7)] + [f"dstran_eng_{i}" for i in range(1, 7)] + [f"sdv_{i}" for i in range(1, 13)]
    top = sorted(range(30), key=lambda i: abs(float(shift[i])), reverse=True)[:8]
    summary: dict[str, Any] = {
        "schema_version": "polycrystal_w7_d01_capture_summary_v1",
        "status": "accepted_live_capture_converted_to_hdf5",
        "trajectory_id": "DEV-R0-UNIAXIAL",
        "role": "development_only_not_training_or_final",
        "source": {"raw_csv": "results/polycrystal_w7/dev_capture.csv", "raw_csv_bytes": raw_path.stat().st_size, "raw_csv_sha256": sha(raw_path), "raw_csv_local_ignored": True, "odb_final_stress_extract": "results/polycrystal_w7/final_stress_ip.csv"},
        "hdf5": {"path": str(target_h5.relative_to(root)).replace("\\", "/"), "bytes": target_h5.stat().st_size, "sha256": sha(target_h5)},
        "shape": {"accepted_increments": T, "elements": E, "ip_per_element": NIP, "sequences_element_ip": E * NIP, "input_raw": list(raw.shape), "target_raw": list(target.shape), "G": list(G.shape)},
        "checks": {"all_finite": True, "captured_prev_stress_vs_next_accepted_truth_max_abs_MPa": max_prev_error, "element_ip_order_verified": True, "feature_ABI": "online-consistent v3 exact evolving lattice frame", "raw_row_count": rows},
        "target_global_increment_statistics_MPa": {"component_rms": [float(v) for v in np.sqrt(np.mean(dglobal.reshape(-1, 6) ** 2, axis=0))], "max_abs": float(np.max(np.abs(dglobal)))},
        "domain_comparison_polycrystal_vs_singlecell_train_normalizer": {"poly_rows": len(flat), "poly_mean": pm.tolist(), "poly_std_population": ps.tolist(), "singlecell_train_mean": tm.tolist(), "singlecell_train_scale": ts.tolist(), "standardized_mean_shift_in_train_scales": shift.tolist(), "poly_std_over_train_scale": (ps / ts).tolist(), "max_abs_standardized_mean_shift": float(np.max(np.abs(shift))), "worst_features": [{"index": int(i), "name": names[i], "standardized_mean_shift": float(shift[i]), "poly_std_over_train_scale": float(ps[i] / ts[i])} for i in top]},
        "interpretation": "Exact accepted-increment live UMAT features for one development RVE. Domain statistics are descriptive; no fitting, calibration, or final-test data used.",
    }
    (out / "d01_capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"rows": rows, "hdf5_bytes": summary["hdf5"]["bytes"], "max_prev_error": max_prev_error, "worst_domain_shift": summary["domain_comparison_polycrystal_vs_singlecell_train_normalizer"]["worst_features"][:3]}))


if __name__ == "__main__":
    main()

