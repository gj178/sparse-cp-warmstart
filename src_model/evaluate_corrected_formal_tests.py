"""One-time frozen evaluation on the four formal_v1 test splits.

Ensemble membership and normalization were frozen in
configs/corrected_symmetry_v2_frozen.json before test ODBs were generated.
No weights, thresholds, hyperparameters or subset choices are changed here.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_test_v2"
SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
SPLITS = ["test_interpolation", "test_unseen_orientation", "test_unseen_path", "test_combined_ood"]
spec = importlib.util.spec_from_file_location("csym", ROOT / "src_model" / "train_corrected_symmetry_v2.py")
csym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(csym)


def mises(a):
    return np.sqrt(
        0.5 * ((a[..., 0] - a[..., 1]) ** 2 + (a[..., 1] - a[..., 2]) ** 2 + (a[..., 2] - a[..., 0]) ** 2)
        + 3 * (a[..., 3] ** 2 + a[..., 4] ** 2 + a[..., 5] ** 2)
    )


def metrics(pred, truth, mask):
    e = (pred - truth)[mask]
    em = mises(pred[mask]) - mises(truth[mask])
    return {
        "n_point_states": int(mask.sum()), "component_RMSE_MPa": float(np.sqrt(np.mean(e * e))),
        "component_MAE_MPa": float(np.mean(np.abs(e))),
        "Mises_RMSE_MPa": float(np.sqrt(np.mean(em * em))),
        "P95_abs_MPa": float(np.percentile(np.abs(e), 95)),
        "P99_abs_MPa": float(np.percentile(np.abs(e), 99)),
        "max_abs_MPa": float(np.abs(e).max()),
    }


def evaluate_split(split):
    manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
    cases = [r for r in manifest if r["split"] == split]
    raw = []
    for c in cases:
        p = ROOT / "data_raw" / "formal_v1" / split / "npz" / (c["trajectory_id"] + ".npz")
        if not p.exists():
            raise FileNotFoundError(p)
        z = np.load(p, allow_pickle=True)
        R = csym.oxford_matrix(c["euler_deg"])
        s = z["stress_ip"].astype(np.float64)
        le = z["log_strain_ip"].astype(np.float64)
        sdv = z["sdv_ip"].astype(np.float64)
        raw.append({"id": c["trajectory_id"], "family": c["family"], "R": R,
                    "S_global": s, "S_c": csym.crystal_stress(s, R),
                    "LE_c": csym.crystal_strain_engineering(le, R), "SDV": sdv})
    xs, _, _, ids, lens, Rs = csym.make_sequences(raw)
    n = len(xs); lmax = max(lens)
    x = np.zeros((n, lmax, 30), np.float32)
    truth = np.zeros((n, lmax, 6), np.float32)
    mask = np.zeros((n, lmax), bool)
    for i in range(n):
        nn = lens[i]; x[i, :nn] = xs[i]; truth[i, :nn] = raw[i // 8]["S_global"][:, i % 8, :]
        mask[i, 1:nn] = True
    xt = torch.from_numpy(x)
    arrays = []
    out = OUT / "predictions" / split
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        model = csym.ResidualGRU().to(csym.device)
        obj = torch.load(ROOT / "models" / "corrected_symmetry_v2" / f"seed_{seed}" / "cubic_symmetry.pt",
                         map_location="cpu", weights_only=False)
        model.load_state_dict(obj["state_dict"]); model.eval()
        pp = []
        with torch.no_grad():
            for st in range(0, n, 64):
                pp.append(model(xt[st:st + 64].to(csym.device)).cpu())
        pp = torch.cat(pp).numpy()
        dc = pp * csym.s_ds.astype(np.float32) + csym.m_ds.astype(np.float32)
        pg = np.zeros((n, lmax, 6), np.float32)
        for i in range(n):
            sg = raw[i // 8]["S_global"][:, i % 8, :]
            prev = np.zeros((lmax, 6), np.float32)
            if lens[i] > 1:
                prev[1:lens[i]] = sg[:-1]
            pg[i] = prev + csym.sample_increment(dc[i], Rs[i]); pg[i, 0] = 0
        arrays.append(pg)
    ens = np.mean(arrays, axis=0)
    np.save(out / "ensemble_predictions_global.npy", ens.astype(np.float32))
    np.save(out / "truth_global.npy", truth)
    np.save(out / "mask.npy", mask)
    # Archived non-symmetric controls, evaluated with identical protocol.
    # Compare corrected single vs non-sym single and corrected five vs
    # non-sym five (matched seeds 20261224..20261228).
    control_paths = [
        ROOT / "models" / "adjustment_v2_corrected" / "gru64_residual.pt",
        *[ROOT / "models" / "ensemble_v2" / f"seed_{s}" / "gru64_residual.pt" for s in SEEDS[1:]],
    ]
    control_arrays = []
    for cpath in control_paths:
        control = csym.ResidualGRU().to(csym.device)
        control_obj = torch.load(cpath, map_location="cpu", weights_only=False)
        control.load_state_dict(control_obj["state_dict"]); control.eval()
        cp = []
        with torch.no_grad():
            for st in range(0, n, 64):
                cp.append(control(xt[st:st + 64].to(csym.device)).cpu())
        cp = torch.cat(cp).numpy()
        cdc = cp * csym.s_ds.astype(np.float32) + csym.m_ds.astype(np.float32)
        cpg = np.zeros((n, lmax, 6), np.float32)
        for i in range(n):
            sg = raw[i // 8]["S_global"][:, i % 8, :]
            prev = np.zeros((lmax, 6), np.float32)
            if lens[i] > 1:
                prev[1:lens[i]] = sg[:-1]
            cpg[i] = prev + csym.sample_increment(cdc[i], Rs[i]); cpg[i, 0] = 0
        control_arrays.append(cpg)
    control_ensemble = np.mean(control_arrays, axis=0)
    np.save(out / "nonsymmetric_five_seed_predictions_global.npy", control_ensemble.astype(np.float32))
    np.save(out / "corrected_single_seed20261224_predictions_global.npy", arrays[0].astype(np.float32))
    result = {
        "n_trajectories": len(raw), "metrics": metrics(ens, truth, mask),
        "corrected_single_seed20261224": metrics(arrays[0], truth, mask),
        "nonsymmetric_single_seed20261224_control": metrics(control_arrays[0], truth, mask),
        "nonsymmetric_five_seed_control": metrics(control_ensemble, truth, mask),
        "five_model_paired_gain_MPa": float(
            metrics(control_ensemble, truth, mask)["component_RMSE_MPa"] - metrics(ens, truth, mask)["component_RMSE_MPa"]
        ),
    }
    rng = np.random.default_rng(20261226)
    def rmse_rows(arr, rows):
        mm = mask[rows]; ee = (arr[rows] - truth[rows])[mm]
        return float(np.sqrt(np.mean(ee * ee)))
    boot5 = []; boot1 = []
    ntraj = len(raw)
    for _ in range(2000):
        sel = rng.integers(0, ntraj, ntraj)
        rows = np.concatenate([np.arange(i * 8, (i + 1) * 8) for i in sel])
        boot5.append(rmse_rows(control_ensemble, rows) - rmse_rows(ens, rows))
        boot1.append(rmse_rows(control_arrays[0], rows) - rmse_rows(arrays[0], rows))
    result["paired_trajectory_bootstrap_RMSE_gain_nonsym_minus_corrected_MPa"] = {
        "five_model_95ci": np.quantile(boot5, [0.025, 0.975]).tolist(),
        "five_model_positive_fraction": float(np.mean(np.asarray(boot5) > 0)),
        "single_model_95ci": np.quantile(boot1, [0.025, 0.975]).tolist(),
        "single_model_positive_fraction": float(np.mean(np.asarray(boot1) > 0)),
        "resampling_unit": "whole formal-test trajectory; 2000 replicates",
    }
    fams = []
    for fam in sorted(set(r["family"] for r in raw)):
        ri = [i for i, r in enumerate(raw) if r["family"] == fam]
        rows = np.concatenate([np.arange(i * 8, (i + 1) * 8) for i in ri])
        mm = mask[rows]; ee = (ens[rows] - truth[rows])[mm]
        fams.append({"family": fam, "trajectories": len(ri), "point_states": int(mm.sum()),
                     "component_RMSE_MPa": float(np.sqrt(np.mean(ee * ee))),
                     "component_MAE_MPa": float(np.mean(np.abs(ee)))})
    result["by_family"] = fams
    result["trajectory_metrics"] = []
    for i, r in enumerate(raw):
        rows = np.arange(i * 8, (i + 1) * 8); mm = mask[rows]
        ee = (ens[rows] - truth[rows])[mm]
        result["trajectory_metrics"].append({"trajectory_id": r["id"], "family": r["family"],
                                               "RMSE_MPa": float(np.sqrt(np.mean(ee * ee))),
                                               "MAE_MPa": float(np.mean(np.abs(ee)))})
    pd.DataFrame(result["trajectory_metrics"]).to_csv(OUT / f"{split}_by_trajectory.csv", index=False)
    print(json.dumps({"split": split, "metrics": result["metrics"], "by_family": fams}), flush=True)
    return result


def main():
    allres = {}
    for split in SPLITS:
        allres[split] = evaluate_split(split)
    (OUT / "corrected_ensemble_test_metrics.json").write_text(json.dumps(allres, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
