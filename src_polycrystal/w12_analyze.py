"""W12-W13 gate report: multipath five-seed validation and inherited baselines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from .w8_evaluate import model_predict
from .w8_poly_train import SEEDS as W8_SEEDS
from .w9_student import CompactGRU
from .w12_normalize import ROOT, W12, records


def rmse(pred, target):
    d = pred.astype(np.float64) - target.astype(np.float64)
    return {"component_RMSE_MPa": float(np.sqrt(np.mean(d * d))), "component_MAE_MPa": float(np.mean(np.abs(d))), "max_abs_component_MPa": float(np.max(np.abs(d)))}


def main() -> None:
    rows = []
    for seed in [20261224, 20261225, 20261226, 20261227, 20261228]:
        p = W12 / "training" / f"seed{seed}_metrics.json"
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))
            rows.append({"seed": seed, "best_epoch": m["best_epoch"], "elapsed_s": m["elapsed_s"], "model": m["model"], "model_sha256": m["model_sha256"], "overall": {k: m["validation_early_stop"][k] for k in ["component_RMSE_MPa", "component_MAE_MPa", "mises_of_error_RMSE_MPa", "max_abs_component_error_MPa"]}, "per_path": {k.split("__")[-1]: v for k, v in m["validation_by_trajectory"].items()}})
    paths = ["tension", "compression", "shear", "nonprop"]
    summary = {}
    for path in paths:
        for metric in ("component_RMSE_MPa", "component_MAE_MPa", "mises_of_error_RMSE_MPa"):
            vals = [r["per_path"][path][metric] for r in rows]
            summary.setdefault(path, {})[metric] = {"mean": float(np.mean(vals)), "sample_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else None, "min": float(min(vals)), "max": float(max(vals))}
    # Evaluate W8 inherited and W13 five-student ensemble only when all five finished.
    baselines = {}
    if len(rows) == 5:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        oldnorm = json.loads((ROOT / "data_processed/online_v3/normalizer_v3.json").read_text())
        newnorm = json.loads((ROOT / "data_polycrystal_w12/normalizer_multipath_train_only_v1.json").read_text())
        students = []
        for seed in [20261224, 20261225, 20261226, 20261227, 20261228]:
            obj = torch.load(ROOT / f"models/polycrystal_w12/compact_gru32_multipath_seed{seed}/student.pt", map_location="cpu", weights_only=False)
            m = CompactGRU(32); m.load_state_dict(obj["state_dict"]); m.to(device).eval(); students.append(m)
        xm = np.asarray(newnorm["input_mean"], np.float32); xs = np.asarray(newnorm["input_scale"], np.float32); ym = np.asarray(newnorm["target_mean"], np.float32); ys = np.asarray(newnorm["target_scale"], np.float32)
        for rec in records():
            if rec["role"] != "validation": continue
            with h5py.File(ROOT / rec["hdf5"], "r") as h:
                tr = h["trajectories"][rec["trajectory_id"]]; raw, tar = tr["input_raw"][:], tr["target_raw"][:]
            t, e, ip, _ = raw.shape; x = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30); y = tar.transpose(1, 2, 0, 3).reshape(e * ip, t, 6)
            oldpreds = []
            for seed in W8_SEEDS:
                oldpreds.append(model_predict(ROOT / f"models/online_consistent_v3/cubic_seed{seed}/gru64.pt", x, oldnorm, device).astype(np.float64))
            xn = torch.from_numpy(((x - xm) / xs).astype(np.float32)); preds = []
            with torch.no_grad():
                for m in students:
                    pieces = []
                    for st in range(0, len(xn), 2048): pieces.append(m(xn[st:st + 2048].to(device)).cpu().numpy())
                    preds.append(np.concatenate(pieces).astype(np.float64) * ys + ym)
            baselines[rec["path_key"]] = {"inherited_singlecell_five_ensemble": rmse(np.mean(oldpreds, axis=0), y), "W13_five_student_ensemble": rmse(np.mean(preds, axis=0), y), "persistence_zero": rmse(np.zeros_like(y), y)}
    # Gate assessment is for this frozen hard-target/no-augmentation recipe.
    gate_reasons = []
    if len(rows) == 5:
        if baselines["shear"]["W13_five_student_ensemble"]["component_RMSE_MPa"] >= baselines["shear"]["persistence_zero"]["component_RMSE_MPa"]:
            gate_reasons.append("shear ensemble validation RMSE does not beat persistence")
        if baselines["tension"]["W13_five_student_ensemble"]["component_RMSE_MPa"] > 3.0:
            gate_reasons.append("tension validation RMSE is much worse than W8 uniaxial specialized student (~1.04 MPa)")
        if summary["nonprop"]["component_RMSE_MPa"]["mean"] > 5.0:
            gate_reasons.append("nonproportional RMSE remains large and dominates overall metric")
        if any(r["overall"]["max_abs_component_error_MPa"] > 30 for r in rows):
            gate_reasons.append("tail component errors exceed 30 MPa on validation")
    passed = len(rows) == 5 and not gate_reasons
    out = {
        "schema_version": "polycrystal_w13_multipath_gate_v1", "status": "evaluated_validation_only" if len(rows) == 5 else "training_incomplete", "seeds": rows, "validation_summary_mean_sd": summary, "ensemble_baselines": baselines,
        "G13_passed": passed, "G13_fail_reasons": gate_reasons,
        "interpretation": "W13 is a negative/mixed five-seed validation screen for the frozen hard-target no-augmentation recipe. All high-dimensional nonprop stress jumps dominate raw component RMSE. Do not open a new final cohort or claim multipath engineering utility under G13; return to W14 protocol/revision with path-balanced loss/target treatment and richer teacher targets.",
    }
    (W12 / "w13_multipath_gate_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"n": len(rows), "means": {p: summary[p]["component_RMSE_MPa"]["mean"] for p in summary}, "baselines": baselines, "passed": passed, "reasons": gate_reasons}, indent=2))


if __name__ == "__main__":
    main()
