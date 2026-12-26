"""Generate calibration-split predictions for the five corrected GRUs.

No parameter is fitted here.  The saved arrays enable calibration diagnostics
for the corrected models; the former models' thresholds are never reused.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("csym", ROOT / "src_model" / "train_corrected_symmetry_v2.py")
csym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(csym)


def mises(a):
    return np.sqrt(
        0.5 * ((a[..., 0] - a[..., 1]) ** 2 + (a[..., 1] - a[..., 2]) ** 2 + (a[..., 2] - a[..., 0]) ** 2)
        + 3 * (a[..., 3] ** 2 + a[..., 4] ** 2 + a[..., 5] ** 2)
    )


def main():
    raw = csym.load_raw("calibration")
    xs, ys, _, ids, lens, Rs = csym.make_sequences(raw)
    n = len(xs)
    lmax = max(lens)
    x = np.zeros((n, lmax, 30), np.float32)
    mask = np.zeros((n, lmax), bool)
    truth = np.zeros((n, lmax, 6), np.float32)
    for i in range(n):
        nn = lens[i]
        x[i, :nn] = xs[i]
        mask[i, :nn] = True
        mask[i, 0] = False
        truth[i, :nn] = raw[i // 8]["S_global"][:, i % 8, :]
    xt = torch.from_numpy(x)
    outdir = ROOT / "results" / "corrected_symmetry_v2" / "calibration_predictions"
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    arrays = []
    for seed in csym.SEEDS if hasattr(csym, "SEEDS") else [20261224, 20261225, 20261226, 20261227, 20261228]:
        model = csym.ResidualGRU().to(csym.device)
        obj = torch.load(
            ROOT / "models" / "corrected_symmetry_v2" / f"seed_{seed}" / "cubic_symmetry.pt",
            map_location="cpu", weights_only=False,
        )
        model.load_state_dict(obj["state_dict"])
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, n, 64):
                preds.append(model(xt[start:start + 64].to(csym.device)).cpu())
        pp = torch.cat(preds).numpy()
        dc = pp * csym.s_ds.astype(np.float32) + csym.m_ds.astype(np.float32)
        pg = np.zeros((n, lmax, 6), np.float32)
        for i in range(n):
            R = Rs[i]
            sg = raw[i // 8]["S_global"][:, i % 8, :]
            prev = np.zeros((lmax, 6), np.float32)
            if lens[i] > 1:
                prev[1:lens[i]] = sg[:-1]
            pg[i] = prev + csym.sample_increment(dc[i], R)
            pg[i, 0] = 0
        arrays.append(pg)
        e = (pg - truth)[mask]
        em = mises(pg[mask]) - mises(truth[mask])
        rec = {
            "seed": seed, "n": int(mask.sum()), "rmse_MPa": float(np.sqrt(np.mean(e * e))),
            "mae_MPa": float(np.mean(np.abs(e))), "mises_rmse_MPa": float(np.sqrt(np.mean(em * em))),
            "p99_abs_MPa": float(np.percentile(np.abs(e), 99)), "max_abs_MPa": float(np.abs(e).max()),
        }
        records.append(rec)
        np.save(outdir / f"seed_{seed}_predictions_global.npy", pg.astype(np.float32))
    ens = np.mean(arrays, axis=0)
    np.save(outdir / "ensemble_predictions_global.npy", ens.astype(np.float32))
    np.save(outdir / "ensemble_std_global.npy", np.std(arrays, axis=0).astype(np.float32))
    np.save(outdir / "truth_global.npy", truth)
    np.save(outdir / "mask.npy", mask)
    e = (ens - truth)[mask]
    em = mises(ens[mask]) - mises(truth[mask])
    result = {
        "split": "calibration", "models_from_validation_only": True, "threshold_fitted_here": False,
        "per_seed": records,
        "ensemble": {
            "n": int(mask.sum()), "rmse_MPa": float(np.sqrt(np.mean(e * e))),
            "mae_MPa": float(np.mean(np.abs(e))), "mises_rmse_MPa": float(np.sqrt(np.mean(em * em))),
            "p99_abs_MPa": float(np.percentile(np.abs(e), 99)), "max_abs_MPa": float(np.abs(e).max()),
        },
    }
    (outdir / "calibration_diagnostics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
