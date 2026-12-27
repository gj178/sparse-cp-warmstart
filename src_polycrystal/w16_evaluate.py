"""W16 evaluate five per-path compact experts and export validation-best single experts."""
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
from .w16_path_experts import DATA, SEEDS, W16, sha

KEYS = ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "head.weight", "head.bias"]


def export_single(path: str, seed: int, out: Path) -> dict[str, Any]:
    obj = torch.load(ROOT / f"models/polycrystal_w16/{path}/compact_gru32_seed{seed}/student.pt", map_location="cpu", weights_only=False)
    flat = np.concatenate([obj["state_dict"][k].detach().cpu().numpy().astype("<f8").ravel() for k in KEYS]); assert flat.size == 3 * 32 * 30 + 3 * 32 * 32 + 6 * 32 + 6 * 32 + 6
    out.mkdir(parents=True, exist_ok=True); flat.tofile(out / "gru_model_0.bin")
    norm = json.loads((DATA / f"normalizer_{path}.json").read_text()); im, sx, ym, sy = [np.asarray(norm[k], dtype="<f8") for k in ("input_mean", "input_scale", "target_mean", "target_scale")]
    np.concatenate([im[:6], sx[:6], im[6:12], sx[6:12], im[12:18], sx[12:18], im[18:30], sx[18:30], ym, sy]).astype("<f8").tofile(out / "residual_normalizer.bin")
    m = {"schema_version": "polycrystal_w16_asset_v1", "kind": "path_compact_gru32", "path_key": path, "selected_seed": seed, "selection": "lowest validation component RMSE among five seeds", "model_sha256": sha(ROOT / f"models/polycrystal_w16/{path}/compact_gru32_seed{seed}/student.pt"), "gru_model_0_bin_sha256": sha(out / "gru_model_0.bin"), "residual_normalizer_bin_sha256": sha(out / "residual_normalizer.bin")}
    (out / "asset_manifest.json").write_text(json.dumps(m, indent=2) + "\n"); return m


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); summary = {}; exports = {}
    for path in ("tension", "compression", "shear"):
        rows = []
        for s in SEEDS:
            p = W16 / f"training/{path}_seed{s}_metrics.json"
            if p.is_file(): rows.append(json.loads(p.read_text()))
        vals = [r["validation"]["component_RMSE_MPa"] for r in rows]
        summary[path] = {"n_seeds": len(rows), "mean": float(np.mean(vals)), "sample_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else None, "min": min(vals), "max": max(vals), "seeds": [{"seed": r["seed"], "best_epoch": r["best_epoch"], "validation": r["validation"]} for r in rows]}
        if len(rows) != 5: continue
        best = min(rows, key=lambda r: r["validation"]["component_RMSE_MPa"]); exports[path] = export_single(path, best["seed"], W16 / "assets" / f"{path}_best")
    # Ensemble validation using all five.
    ensembles = {}; norm = json.loads((DATA / "normalizer_tension.json").read_text())
    # Different paths have different normalizers; process one path at a time.
    for path in ("tension", "compression", "shear"):
        if path not in exports: continue
        norm = json.loads((DATA / f"normalizer_{path}.json").read_text()); xm, sx, ym, sy = [np.asarray(norm[k], np.float32) for k in ("input_mean", "input_scale", "target_mean", "target_scale")]
        rec = next(r for r in records() if r["role"] == "validation" and r["path_key"] == path)
        with h5py.File(ROOT / rec["hdf5"], "r") as h:
            tr = h["trajectories"][rec["trajectory_id"]]; raw, tar = tr["input_raw"][:], tr["target_raw"][:]
        t, e, ip, _ = raw.shape; x = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30); y = tar.transpose(1, 2, 0, 3).reshape(e * ip, t, 6)
        xn = torch.from_numpy(((x - xm) / sx).astype(np.float32)); preds = []
        for s in SEEDS:
            obj = torch.load(ROOT / f"models/polycrystal_w16/{path}/compact_gru32_seed{s}/student.pt", map_location="cpu", weights_only=False); m = CompactGRU(32); m.load_state_dict(obj["state_dict"]); m.to(device).eval()
            with torch.no_grad(): pp = m(xn.to(device)).cpu().numpy()
            preds.append(pp * sy + ym)
        ensembles[path] = rmse(np.mean(preds, axis=0), y)
    old = json.loads((ROOT / "results/polycrystal_w12/w13_multipath_gate_report.json").read_text())["ensemble_baselines"]
    payload = {"schema_version": "polycrystal_w16_path_experts_validation_v1", "status": "per_path_five_seed_training_complete" if len(exports) == 3 else "training_incomplete", "summary": summary, "five_seed_ensemble": ensembles, "inherited_reference": {p: old[p]["inherited_singlecell_five_ensemble"] for p in ensembles}, "persistence": {p: old[p]["persistence_zero"] for p in ensembles}, "validation_best_exports": exports, "scope": "Three independent compact path experts only; nonprop uses W15 safe gate; validation only, no final."}
    (W16 / "path_experts_validation_report.json").write_text(json.dumps(payload, indent=2) + "\n"); print(json.dumps({"means": {p: v["mean"] for p, v in summary.items()}, "ensemble": ensembles, "best": {p: v["selected_seed"] for p, v in exports.items()}}))


if __name__ == "__main__": main()
