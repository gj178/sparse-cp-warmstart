"""W14 validation analysis: path-balanced distillation and expert routing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from .w9_student import CompactGRU
from .w12_normalize import ROOT, records
from .w12_analyze import rmse

SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
W14 = ROOT / "results/polycrystal_w14"


def main() -> None:
    rows = [json.loads((W14 / f"training/seed{s}_metrics.json").read_text()) for s in SEEDS]
    paths = ["tension", "compression", "shear", "nonprop"]
    summary = {}
    for p in paths:
        vals = [r["validation_paths"][p]["component_RMSE_MPa"] for r in rows]
        summary[p] = {"mean": float(np.mean(vals)), "sample_sd_ddof1": float(np.std(vals, ddof=1)), "min": min(vals), "max": max(vals), "individual_max_abs_worst": max(r["validation_paths"][p]["max_abs_component_MPa"] for r in rows)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = json.loads((ROOT / "data_polycrystal_w12/normalizer_multipath_train_only_v1.json").read_text())
    xm, xs, ym, ys = [np.asarray(norm[k], np.float32) for k in ("input_mean", "input_scale", "target_mean", "target_scale")]
    models = []
    for s in SEEDS:
        obj = torch.load(ROOT / f"models/polycrystal_w14/distill_gru32_seed{s}/student.pt", map_location="cpu", weights_only=False)
        m = CompactGRU(32); m.load_state_dict(obj["state_dict"]); m.to(device).eval(); models.append(m)
    ens = {}
    for rec in records():
        if rec["role"] != "validation": continue
        with h5py.File(ROOT / rec["hdf5"], "r") as h:
            tr = h["trajectories"][rec["trajectory_id"]]; raw, tar = tr["input_raw"][:], tr["target_raw"][:]
        t, e, ip, _ = raw.shape; x = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30); y = tar.transpose(1, 2, 0, 3).reshape(e * ip, t, 6)
        xn = torch.from_numpy(((x - xm) / xs).astype(np.float32)); preds = []
        with torch.no_grad():
            for m in models:
                pieces = []
                for st in range(0, len(xn), 2048): pieces.append(m(xn[st:st + 2048].to(device)).cpu().numpy())
                preds.append(np.concatenate(pieces).astype(np.float64) * ys + ym)
        ens[rec["path_key"]] = rmse(np.mean(preds, axis=0), y)
    old = json.loads((ROOT / "results/polycrystal_w12/w13_multipath_gate_report.json").read_text())["ensemble_baselines"]
    routed = {}
    for p in paths:
        routed[p] = {"source": "inherited_singlecell_five_ensemble" if p != "nonprop" else "W14_five_student_ensemble", **({"inherited_singlecell_five_ensemble": old[p]["inherited_singlecell_five_ensemble"]} if p != "nonprop" else ens[p])}
    # Quantitative relative change of W14 students vs W13 five-seed individual means.
    w13 = json.loads((ROOT / "results/polycrystal_w12/w13_multipath_gate_report.json").read_text())["validation_summary_mean_sd"]
    changes = {p: (summary[p]["mean"] - w13[p]["component_RMSE_MPa"]["mean"]) / w13[p]["component_RMSE_MPa"]["mean"] for p in paths}
    payload = {
        "schema_version": "polycrystal_w14_optimized_validation_v1", "status": "five_seeds_complete_validation_only", "seeds": [{"seed": r["seed"], "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"], "model": r["model"], "model_sha256": r["model_sha256"], "paths": r["validation_paths"]} for r in rows],
        "student_mean_sd_by_path": summary, "student_ensemble": ens, "inherited_reference": old, "relative_change_vs_W13_student_mean": changes,
        "path_routed_validation_mixture": routed,
        "assessment": {"recipe_improved": all(v < 0 for v in changes.values()), "student_beats_inherited_on_ordinary_three": all(ens[p]["component_RMSE_MPa"] < old[p]["inherited_singlecell_five_ensemble"]["component_RMSE_MPa"] for p in ("tension", "compression", "shear")), "routed_mixture_uses_path_label": True, "enters_final_or_real_Newton": False},
        "interpretation": "Path-balanced teacher distillation plus inverse target-energy weights improves every path over W13 students, especially ordinary tension/compression/shear. It still does not beat inherited single-cell ensemble on those three paths. Best validation-only construction is an explicit path-routed mixture: inherited ensemble for ordinary paths and W14 students for nonprop. Routing uses the known loading prescription; a deployable autonomous router is not validated. Nonprop tails remain large; no calibration/final/engineering acceleration claim.",
    }
    out = W14 / "optimized_validation_report.json"; out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"student_mean": {p: summary[p]["mean"] for p in paths}, "ensemble": ens, "changes": changes, "assessment": payload["assessment"]}, indent=2))


if __name__ == "__main__":
    main()
