"""W12: registry and train-only normalizer for four-family multipath data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W12 = ROOT / "results/polycrystal_w12"
OUT = ROOT / "data_polycrystal_w12"
ACTIVE = {
    "PC-RVE-TRAIN-A-001": "train", "PC-RVE-TRAIN-A-002": "train", "PC-RVE-TRAIN-A-003": "validation",
    "PC-RVE-CALIBRATION-A-001": "calibration",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


import hashlib


def records() -> list[dict[str, Any]]:
    rows = []
    for rve, role in ACTIVE.items():
        # Tension W8 accepted HDF5 files.
        tension_role = "calibration" if role == "calibration" else role
        tp = ROOT / f"data_polycrystal_w8/{tension_role}/{rve}-UNIAXIAL-accepted-v1.h5"
        rows.append({"rve_id": rve, "role": role, "path_key": "tension", "family": "uniaxial_macro_stress_tension", "trajectory_id": rve, "hdf5": str(tp.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(tp)})
        for path_key in ("compression", "shear", "nonprop"):
            if rve == "PC-RVE-TRAIN-A-001" and path_key == "compression":
                p = ROOT / "data_polycrystal_w10/multipath/PC-RVE-TRAIN-A-001__W5_UNIAXIAL_COMPRESSION-accepted-v1.h5"
            else:
                p = OUT / "multipath" / f"{rve}__{path_key}-accepted-v1.h5"
            tid = f"{rve}__W5_UNIAXIAL_COMPRESSION" if rve == "PC-RVE-TRAIN-A-001" and path_key == "compression" else f"{rve}__{path_key}"
            # w10 producer used different compression trajectory ID suffix.
            if not p.is_file():
                raise FileNotFoundError(p)
            family = {"compression": "uniaxial_macro_stress_compression", "shear": "shear", "nonprop": "nonproportional_cyclic"}[path_key]
            rows.append({"rve_id": rve, "role": role, "path_key": path_key, "family": family, "trajectory_id": tid, "hdf5": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(p)})
    ids = [(r["rve_id"], r["path_key"]) for r in rows]
    if len(rows) != 16 or len(set(ids)) != 16:
        raise AssertionError("multipath registry")
    return rows


def normalize() -> dict[str, Any]:
    rows = records()
    train = [r for r in rows if r["role"] == "train"]
    s1 = np.zeros(30, np.float64); s2 = np.zeros(30, np.float64); t1 = np.zeros(6, np.float64); t2 = np.zeros(6, np.float64); count = 0
    per_path = {}
    for row in train:
        pc = 0
        with h5py.File(ROOT / row["hdf5"], "r") as h:
            tr = h["trajectories"][row["trajectory_id"]]
            for t in range(tr["input_raw"].shape[0]):
                x = tr["input_raw"][t].reshape(-1, 30); y = tr["target_raw"][t].reshape(-1, 6)
                xf = x.astype(np.float64); yf = y.astype(np.float64)
                s1 += xf.sum(0); s2 += (xf * xf).sum(0); t1 += yf.sum(0); t2 += (yf * yf).sum(0); count += len(x); pc += len(x)
        per_path[f"{row['rve_id']}__{row['path_key']}"] = pc
    mean = s1 / count; scale = np.sqrt(np.maximum(s2 / count - mean * mean, 0)); tmean = t1 / count; tscale = np.sqrt(np.maximum(t2 / count - tmean * tmean, 0))
    if np.min(scale) <= 0 or np.min(tscale) <= 0:
        raise AssertionError("degenerate normalizer")
    names = [f"prev_stress_{i}" for i in range(1, 7)] + [f"hencky_eng_{i}" for i in range(1, 7)] + [f"dstran_eng_{i}" for i in range(1, 7)] + [f"sdv_{i}" for i in range(1, 13)]
    norm = {
        "version": "polycrystal_w12_multipath_train_only_v1", "fit_roles": ["train"], "fit_rve_ids": ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"],
        "fit_path_keys": ["tension", "compression", "shear", "nonprop"], "excluded_roles": ["validation", "calibration", "final"],
        "rows": int(count), "rows_by_train_trajectory": per_path, "population_ddof": 0,
        "input_mean": mean.tolist(), "input_scale": scale.tolist(), "target_mean": tmean.tolist(), "target_scale": tscale.tolist(), "feature_names": names,
        "provenance": train, "interpretation": "Refitted from all four accepted path families on the two frozen train RVEs only; validation/calibration never entered mean or scale.",
    }
    OUT.mkdir(parents=True, exist_ok=True); W12.mkdir(parents=True, exist_ok=True)
    (OUT / "normalizer_multipath_train_only_v1.json").write_text(json.dumps(norm, indent=2) + "\n", encoding="utf-8", newline="\n")
    (W12 / "d09_multipath_registry.json").write_text(json.dumps({"schema_version": "polycrystal_w12_d09_registry_v1", "status": "four_paths_four_active_roles_complete", "records": rows, "counts": {"trajectories": 16, "train": 8, "validation": 4, "calibration": 4}}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return norm


if __name__ == "__main__":
    n = normalize()
    print(json.dumps({"rows": n["rows"], "rows_by_train_trajectory": n["rows_by_train_trajectory"], "max_scale": max(n["input_scale"]), "target_scale": n["target_scale"]}))
