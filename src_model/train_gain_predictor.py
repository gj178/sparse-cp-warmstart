"""Train an exploratory per-state inner-Newton gain predictor.

Labels are measured only on 12 formal *train* trajectories (two orientations
per path family).  Each trajectory has a record run and a full-hybrid run.
Hyperparameters are compared only by group cross-validation on those train
trajectories.  The six OR008 validation trajectories are an external
diagnostic and are never used to fit or select the predictor.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"D:\lunwen")
LOG = ROOT / "results" / "gain_training_logs"
OUT = ROOT / "results" / "gain_predictor"
OUT.mkdir(parents=True, exist_ok=True)
META = json.loads((ROOT / "configs" / "gain_training_trajectories.json").read_text())
META_BY_ID = {row["trajectory_id"]: row for row in META}
BASE_COLS = [f"delta{i}" for i in range(1, 7)]


def make_features(frame: pd.DataFrame, stdmax, delta: np.ndarray, kinc: np.ndarray,
                  npt: np.ndarray, target_increments: np.ndarray) -> pd.DataFrame:
    delta = np.asarray(delta, dtype=float)
    stdmax = np.asarray(stdmax, dtype=float)
    kinc = np.asarray(kinc, dtype=float)
    npt = np.asarray(npt, dtype=float)
    target = np.asarray(target_increments, dtype=float)
    out = pd.DataFrame(index=frame.index)
    out["stdmax"] = stdmax
    out["log_stdmax"] = np.log1p(stdmax)
    for i in range(6):
        out[f"delta{i + 1}"] = delta[:, i]
        out[f"abs_delta{i + 1}"] = np.abs(delta[:, i])
    out["delta_l2"] = np.linalg.norm(delta, axis=1)
    out["delta_l1"] = np.abs(delta).sum(axis=1)
    out["delta_linf"] = np.abs(delta).max(axis=1)
    out["log_delta_l2"] = np.log1p(out["delta_l2"])
    out["std_x_norm"] = stdmax * out["delta_l2"]
    out["std_over_norm"] = stdmax / (out["delta_l2"] + 1e-6)
    out["log_kinc"] = np.log1p(kinc)
    out["sqrt_kinc"] = np.sqrt(kinc)
    out["progress"] = kinc / target
    out["progress2"] = out["progress"] ** 2
    out["early"] = (out["progress"] < 0.25).astype(float)
    out["middle"] = ((out["progress"] >= 0.25) & (out["progress"] < 0.75)).astype(float)
    out["late"] = (out["progress"] >= 0.75).astype(float)
    out["npt8"] = npt / 8.0
    out["npt_sin"] = np.sin(2 * np.pi * npt / 8.0)
    out["npt_cos"] = np.cos(2 * np.pi * npt / 8.0)
    return out


def load_training():
    frames = []
    for pid, meta in META_BY_ID.items():
        rec = pd.read_csv(LOG / f"gainrec_{pid}.csv")
        full = pd.read_csv(LOG / f"gainfull_{pid}.csv")
        if len(rec) != len(full):
            raise ValueError(f"row mismatch {pid}")
        if not np.array_equal(rec[["kinc", "npt"]].to_numpy(), full[["kinc", "npt"]].to_numpy()):
            raise ValueError(f"order mismatch {pid}")
        if int(full.used.sum()) != len(full):
            raise ValueError(f"not every state used in {pid}")
        delta = full.local_iters.to_numpy(int) - rec.local_iters.to_numpy(int)
        x = make_features(rec, rec.stdmax, rec[BASE_COLS].to_numpy(), rec.kinc, rec.npt,
                          np.full(len(rec), meta["target_increments"]))
        x.insert(0, "trajectory_id", pid)
        x.insert(1, "family", meta["family"])
        x.insert(2, "orientation_id", meta["orientation_id"])
        x.insert(3, "kinc", rec.kinc.to_numpy())
        x.insert(4, "npt", rec.npt.to_numpy())
        x["record_iters"] = rec.local_iters.to_numpy()
        x["full_iters"] = full.local_iters.to_numpy()
        x["target_delta"] = delta
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def load_external():
    label_path = ROOT / "results" / "online_crosspath" / "fullhybrid_benefit_labels.csv"
    labels = pd.read_csv(label_path)
    frames = []
    manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
    targets = {row["trajectory_id"]: row for row in manifest}
    for pid, g in labels.groupby("id", sort=False):
        rec_path = (ROOT / "results" / "online_predict" / "record_FV1_0641_v15.csv"
                    if pid == "FV1_0641" else
                    ROOT / "results" / "online_crosspath" / f"record_{pid}.csv")
        rec = pd.read_csv(rec_path)
        x = make_features(rec, g.stdmax.to_numpy(), rec[BASE_COLS].to_numpy(), g.kinc.to_numpy(),
                          g.npt.to_numpy(), np.full(len(g), targets[pid]["path"]["target_increments"]))
        x.insert(0, "trajectory_id", pid)
        x.insert(1, "family", g.family.iloc[0])
        x["target_delta"] = g.delta.to_numpy()
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def models():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "hist_gb": HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=80, l2_regularization=1.0, random_state=20261224),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=250, max_depth=12, min_samples_leaf=30, max_features=0.8,
            n_jobs=-1, random_state=20261224),
    }


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "rmse": float(root_mean_squared_error(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "spearman": float(spearmanr(y, pred).statistic),
    }


def policy(y: np.ndarray, accept: np.ndarray) -> dict:
    selected = y[accept]
    return {
        "accepted": int(accept.sum()),
        "coverage_percent": float(100 * accept.mean()),
        "net_delta": int(selected.sum()),
        "improved": int((selected < 0).sum()),
        "worsened": int((selected > 0).sum()),
        "unchanged": int((selected == 0).sum()),
        "saving_vs_oracle_percent": float(0.0 if y[y < 0].sum() == 0 else
                                           100 * (-selected.sum()) / (-y[y < 0].sum())),
    }


def main() -> None:
    data = load_training()
    feature_cols = [c for c in data.columns if c not in
                    {"trajectory_id", "family", "orientation_id", "kinc", "npt",
                     "record_iters", "full_iters", "target_delta"}]
    X, y = data[feature_cols].to_numpy(float), data.target_delta.to_numpy(float)
    groups = data.trajectory_id.to_numpy()
    report = {
        "rows": len(data), "features": feature_cols,
        "train_trajectories": META,
        "baseline_local_iterations": int(data.record_iters.sum()),
        "target_sum": int(y.sum()),
        "beneficial_states": int((y < 0).sum()),
        "oracle_saving_iterations": int(-y[y < 0].sum()),
        "oracle_delta_percent": float(100 * y[y < 0].sum() / data.record_iters.sum()),
        "candidates": {},
    }
    fitted = models()
    oof_by_model = {}
    for name, prototype in fitted.items():
        oof = np.zeros(len(data))
        # GroupKFold by trajectory: no state from a held-out trajectory is in training.
        for held in sorted(set(groups)):
            test = groups == held
            model = prototype.__class__(**prototype.get_params()) if not hasattr(prototype, "steps") else make_pipeline(StandardScaler(), Ridge(alpha=100.0))
            model.fit(X[~test], y[~test])
            oof[test] = model.predict(X[test])
        oof_by_model[name] = oof
        thresholds = {}
        for threshold in [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]:
            thresholds[str(threshold)] = policy(y, oof <= threshold)
        report["candidates"][name] = {
            "group_cv_metrics": metrics(y, oof), "fixed_threshold_policies": thresholds,
        }
        print(name, report["candidates"][name]["group_cv_metrics"],
              "at0", thresholds["0.0"])
    # Fixed selection rule: lowest OOF RMSE among the three prespecified models.
    best_name = min(report["candidates"], key=lambda n: report["candidates"][n]["group_cv_metrics"]["rmse"])
    report["selected_by_train_group_cv"] = best_name
    oof = oof_by_model[best_name]
    data["oof_prediction"] = oof
    data.to_csv(OUT / "train_gain_predictions_oof.csv", index=False)
    report["selected_group_cv"] = report["candidates"][best_name]

    # Refit the selected model on all 12 train trajectories.
    final = models()[best_name]
    final.fit(X, y)
    joblib.dump({"model": final, "features": feature_cols, "training_csv": str(OUT / "train_gain_labels.csv")},
                OUT / "gain_predictor.joblib")
    data.drop(columns=[c for c in data.columns if c.startswith("oof_")]).to_csv(
        OUT / "train_gain_labels.csv", index=False)

    # External diagnostic only; no fitting or threshold selection on these rows.
    external = load_external()
    ext_pred = final.predict(external[feature_cols].to_numpy(float))
    external["prediction"] = ext_pred
    external.to_csv(OUT / "validation_gain_predictions.csv", index=False)
    report["external_OR008_validation"] = {
        "rows": len(external), "metrics": metrics(external.target_delta.to_numpy(float), ext_pred),
        "policy_pred_le_0": policy(external.target_delta.to_numpy(float), ext_pred <= 0.0),
        "baseline_always_full": policy(external.target_delta.to_numpy(float), np.ones(len(external), bool)),
        "baseline_low_std_0.45": policy(external.target_delta.to_numpy(float), external.stdmax.to_numpy() <= 0.45),
        "baseline_two_band_0.45_3": policy(external.target_delta.to_numpy(float),
                                             (external.stdmax.to_numpy() <= 0.45) | (external.stdmax.to_numpy() >= 3.0)),
    }
    by_path = {}
    for fam, g in external.groupby("family", sort=False):
        by_path[fam] = {
            "policy_le_0": policy(g.target_delta.to_numpy(float), g.prediction.to_numpy() <= 0.0),
            "mean_prediction": float(g.prediction.mean()), "mean_target": float(g.target_delta.mean()),
        }
    report["external_by_path"] = by_path
    train_by_path = {}
    for fam, g in data.groupby("family", sort=False):
        train_by_path[fam] = {"target_sum": int(g.target_delta.sum()),
                              "oracle": int(-g.target_delta[g.target_delta < 0].sum()),
                              "oof_le_0": policy(g.target_delta.to_numpy(float), g.oof_prediction.to_numpy() <= 0.0)}
    report["train_oof_by_path"] = train_by_path
    # Compare every prespecified candidate after refitting on all train rows.
    # Ridge is retained separately as the low-cost linear deployment candidate;
    # ExtraTrees remains the offline accuracy candidate.
    report["candidate_external_OR008"] = {}
    external_y = external.target_delta.to_numpy(float)
    for name, candidate in models().items():
        candidate.fit(X, y)
        pred = candidate.predict(external[feature_cols].to_numpy(float))
        report["candidate_external_OR008"][name] = {
            "metrics": metrics(external_y, pred),
            "policies": {str(th): policy(external_y, pred <= th)
                         for th in [-1.0, -0.5, -0.25, 0.0, 0.25]},
        }
        if name == "ridge":
            joblib.dump({"model": candidate, "features": feature_cols,
                         "decision_threshold": -0.5}, OUT / "ridge_gain_predictor.joblib")
    report["ridge_candidate_note"] = (
        "Ridge is a linear low-cost candidate requiring only feature scaling and one dot product. "
        "The -0.5 threshold is a conservative train-OOF operating point; external OR008 is a "
        "secondary diagnostic, not a locked test."
    )
    (OUT / "gain_predictor_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SELECTED", best_name)
    print("EXTERNAL", json.dumps(report["external_OR008_validation"], indent=2))
    print("EXTERNAL_BY_PATH", json.dumps(by_path, indent=2))


if __name__ == "__main__":
    main()
