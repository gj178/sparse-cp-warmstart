"""RVE-disjoint evaluation of poly-trained and inherited frozen GRU models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

from .w8_poly_train import ROOT, SEEDS, W8, ResidualGRU, active, h5_path
from .w8_sparse_mlp import SparseMLP


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mises(v: np.ndarray) -> np.ndarray:
    return np.sqrt(0.5 * ((v[..., 0] - v[..., 1]) ** 2 + (v[..., 1] - v[..., 2]) ** 2 + (v[..., 2] - v[..., 0]) ** 2) + 3 * (v[..., 3] ** 2 + v[..., 4] ** 2 + v[..., 5] ** 2))


def metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    diff = pred.astype(np.float64) - target.astype(np.float64)
    return {
        "component_RMSE_MPa": float(np.sqrt(np.mean(diff**2))),
        "component_MAE_MPa": float(np.mean(np.abs(diff))),
        "vector_L2_RMSE_MPa": float(np.sqrt(np.mean(np.sum(diff**2, axis=-1)))),
        "mises_of_error_RMSE_MPa": float(np.sqrt(np.mean(mises(diff) ** 2))),
        "max_abs_component_error_MPa": float(np.max(np.abs(diff))),
        "P95_abs_MPa": float(np.percentile(np.abs(diff), 95)),
        "P99_abs_MPa": float(np.percentile(np.abs(diff), 99)),
        "prediction_max_abs_MPa": float(np.max(np.abs(pred))),
        "all_finite": bool(np.isfinite(pred).all()),
    }


def model_predict(path: Path, xraw: np.ndarray, normalizer: dict[str, Any], device: torch.device) -> np.ndarray:
    xm = np.asarray(normalizer["input_mean"], np.float32)
    xs = np.asarray(normalizer["input_scale"], np.float32)
    ym = np.asarray(normalizer["target_mean"], np.float32)
    ys = np.asarray(normalizer["target_scale"], np.float32)
    xn = torch.from_numpy(((xraw - xm) / xs).astype(np.float32))
    obj = torch.load(path, map_location="cpu", weights_only=False)
    model = ResidualGRU()
    model.load_state_dict(obj["state_dict"])
    model.to(device).eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(xn), 2048):
            out = model(xn[start:start + 2048].to(device)).cpu().numpy()
            pieces.append(out * ys + ym)
    return np.concatenate(pieces).astype(np.float32)


def mlp_predict(path: Path, xraw: np.ndarray, normalizer: dict[str, Any], device: torch.device) -> np.ndarray:
    xm = np.asarray(normalizer["input_mean"], np.float32)
    xs = np.asarray(normalizer["input_scale"], np.float32)
    ym = np.asarray(normalizer["target_mean"], np.float32)
    ys = np.asarray(normalizer["target_scale"], np.float32)
    n, t, _ = xraw.shape
    flat = torch.from_numpy(((xraw.reshape(-1, 30) - xm) / xs).astype(np.float32))
    obj = torch.load(path, map_location="cpu", weights_only=False)
    model = SparseMLP(int(obj["hidden"]))
    model.load_state_dict(obj["state_dict"])
    model.to(device).eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(flat), 32768):
            out = model(flat[start:start + 32768].to(device)).cpu().numpy()
            pieces.append(out * ys + ym)
    return np.concatenate(pieces).astype(np.float32).reshape(n, t, 6)


def evaluate_role(role: str, device: torch.device) -> list[dict[str, Any]]:
    poly_norm = json.loads((ROOT / "data_polycrystal_w8/normalizer_d03_train_only_v1.json").read_text(encoding="utf-8"))
    old_norm = json.loads((ROOT / "data_processed/online_v3/normalizer_v3.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for row in active(role):
        path = h5_path(row)
        if not path.is_file():
            results.append({"rve_id": row["rve_id"], "role": role, "status": "not_generated"})
            continue
        with h5py.File(path, "r") as handle:
            traj = handle["trajectories"][row["rve_id"]]
            raw = traj["input_raw"][:]  # T,E,IP,30
            target = traj["target_raw"][:]  # T,E,IP,6
            g = traj["G"][:]
        t, e, ip, _ = raw.shape
        xraw = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30)
        yraw = target.transpose(1, 2, 0, 3).reshape(e * ip, t, 6)
        model_metrics: dict[str, Any] = {}
        predictions: dict[int, np.ndarray] = {}
        for seed in SEEDS:
            mp = ROOT / "models/polycrystal_w8" / f"gru_poly_seed{seed}" / "gru64.pt"
            if not mp.is_file():
                continue
            pred = model_predict(mp, xraw, poly_norm, device)
            predictions[seed] = pred
            model_metrics[str(seed)] = {"path": str(mp.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(mp), **metrics(pred, yraw)}
        poly_ensemble = np.mean(np.stack(list(predictions.values())), axis=0) if predictions else None
        old_predictions = []
        old_metrics: dict[str, Any] = {}
        for seed in SEEDS:
            mp = ROOT / "models/online_consistent_v3" / f"cubic_seed{seed}" / "gru64.pt"
            pred = model_predict(mp, xraw, old_norm, device)
            old_predictions.append(pred)
            old_metrics[str(seed)] = {"sha256": sha(mp), **metrics(pred, yraw)}
        old_ensemble = np.mean(np.stack(old_predictions), axis=0)
        rec: dict[str, Any] = {
            "rve_id": row["rve_id"], "role": role, "status": "evaluated_once", "hdf5": str(path.relative_to(ROOT)).replace("\\", "/"), "hdf5_sha256": sha(path),
            "sequences": int(e * ip), "time_increments": int(t), "point_states": int(e * ip * t),
            "normalizer": {"fit_rve_ids": poly_norm["fit_rve_ids"], "rows": poly_norm["rows"]},
            "poly_models": model_metrics,
            "poly_ensemble": None if poly_ensemble is None else metrics(poly_ensemble, yraw),
            "inherited_singlecell_zero_shot_each": old_metrics,
            "inherited_singlecell_zero_shot_ensemble": metrics(old_ensemble, yraw),
            "persistence_zero_increment": metrics(np.zeros_like(yraw), yraw),
        }
        mlp_path = ROOT / "models/polycrystal_w8/sparse_mlp24_seed20261226.pt"
        if mlp_path.is_file():
            mlp_pred = mlp_predict(mlp_path, xraw, poly_norm, device)
            rec["sparse_mlp24_primary"] = {"path": str(mlp_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(mlp_path), **metrics(mlp_pred, yraw)}
        if poly_ensemble is not None:
            rec["relative_component_rmse_reduction_vs_persistence"] = float(1.0 - rec["poly_ensemble"]["component_RMSE_MPa"] / rec["persistence_zero_increment"]["component_RMSE_MPa"])
            rec["relative_component_rmse_reduction_vs_inherited_ensemble"] = float(1.0 - rec["poly_ensemble"]["component_RMSE_MPa"] / rec["inherited_singlecell_zero_shot_ensemble"]["component_RMSE_MPa"])
        results.append(rec)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", nargs="+", default=["train", "validation", "calibration", "final"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for role in args.roles:
        rows.extend(evaluate_role(role, device))
    payload = {
        "schema_version": "polycrystal_w8_increment_evaluation_v1",
        "status": "offline_open_loop_increment_evaluation_not_newton_speed",
        "target": "accepted global stress increments rotated to evolving crystal frame, MPa",
        "independent_unit": "RVE; point_states are repeated measurements",
        "normalizer": "poly train RVEs only; inherited baseline uses frozen single-cell normalizer",
        "rows": rows,
    }
    out = W8 / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "increment_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    for rec in rows:
        if rec["status"] == "evaluated_once" and rec["poly_ensemble"]:
            print("W8_EVAL", json.dumps({"role": rec["role"], "rve": rec["rve_id"], "poly_RMSE": rec["poly_ensemble"]["component_RMSE_MPa"], "inherited_RMSE": rec["inherited_singlecell_zero_shot_ensemble"]["component_RMSE_MPa"], "persistence_RMSE": rec["persistence_zero_increment"]["component_RMSE_MPa"]}), flush=True)


if __name__ == "__main__":
    main()
