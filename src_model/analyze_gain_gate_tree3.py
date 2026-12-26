"""Fit and audit the shallow counterfactual gain tree and its cosine rule.

Labels are measured, paired Abaqus counterfactuals:
``delta = hybrid_local_iters - record_local_iters`` (negative is useful).
Only cheap pre-GRU features are used.  Leave-one-orientation-out predictions
are reported separately from the final tree that is evaluated on OR008.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gain_gate_v3"
FEATURES = [
    "cos",
    "inc_norm",
    "inc_max",
    "progress",
    "mises_prev",
    "sdv_abs_norm",
    "sdv_activity_norm",
    "sdv_activity_max",
]
COSINE_RULE_THRESHOLD = 0.99
TREE_KWARGS = dict(
    max_depth=3,
    min_samples_leaf=100,
    random_state=1,
)


def selection_metrics(frame, mask, prediction_column=None):
    delta = frame.delta.to_numpy(int) if "delta" in frame else None
    mask = np.asarray(mask, dtype=bool)
    chosen = delta[mask]
    return {
        "accepted": int(mask.sum()),
        "coverage_percent": float(100.0 * mask.mean()),
        "net_delta_iters": int(chosen.sum()),
        "net_saved_iters": int(-chosen.sum()),
        "beneficial_states": int((chosen < 0).sum()),
        "harmful_states": int((chosen > 0).sum()),
        "unchanged_states": int((chosen == 0).sum()),
    }


def grouped_metrics(frame, mask, group_column):
    mask = np.asarray(mask, dtype=bool)
    result = {}
    for name in sorted(frame[group_column].unique()):
        selected = mask & (frame[group_column].to_numpy() == name)
        delta = frame.delta.to_numpy(int)[selected]
        result[str(name)] = {
            "accepted": int(selected.sum()),
            "net_delta_iters": int(delta.sum()),
            "beneficial_states": int((delta < 0).sum()),
            "harmful_states": int((delta > 0).sum()),
        }
    return result


def leaf_paths(model):
    """Return every leaf's split path and learned mean response."""
    tree = model.tree_
    paths = []

    def walk(node, path):
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:
            paths.append(
                {
                    "leaf_id": len(paths),
                    "prediction": float(tree.value[node].reshape(-1)[0]),
                    "rules": path,
                }
            )
            return
        feature = FEATURES[tree.feature[node]]
        threshold = float(tree.threshold[node])
        walk(left, path + [{"feature": feature, "op": "<=", "threshold": threshold}])
        walk(right, path + [{"feature": feature, "op": ">", "threshold": threshold}])

    walk(0, [])
    return paths


def main():
    labels = pd.read_csv(OUT / "gate_counterfactual_predictions.csv")
    x = labels[FEATURES].to_numpy(float)
    y = labels.delta.to_numpy(float)
    orientation = labels.orientation.to_numpy()
    loocv_prediction = np.zeros(len(labels), dtype=float)
    fold_trees = []
    for held_out in sorted(np.unique(orientation)):
        train = orientation != held_out
        test = ~train
        model = DecisionTreeRegressor(**TREE_KWARGS).fit(x[train], y[train])
        loocv_prediction[test] = model.predict(x[test])
        fold_mask = test & (loocv_prediction < 0.0)
        fold_delta = labels.delta.to_numpy(int)[fold_mask]
        fold_trees.append(
            {
                "held_out_orientation": str(held_out),
                "tree_depth": int(model.get_depth()),
                "leaves": int(model.get_n_leaves()),
                "root_feature": FEATURES[int(model.tree_.feature[0])],
                "root_threshold": float(model.tree_.threshold[0]),
                **selection_metrics(labels, fold_mask),
            }
        )

    labels["tree3_loocv_pred_delta"] = loocv_prediction
    tree_mask = loocv_prediction < 0.0
    cosine_mask = labels.cos.to_numpy(float) <= COSINE_RULE_THRESHOLD
    final_model = DecisionTreeRegressor(**TREE_KWARGS).fit(x, y)
    joblib.dump(final_model, OUT / "cheap_gate_tree3.joblib")
    paths = leaf_paths(final_model)
    root_threshold = float(final_model.tree_.threshold[0])
    loocv = {
        "scope": (
            "31,200 states from 24 frozen calibration trajectories; "
            "leave-one-orientation-out predictions"
        ),
        "sign_convention": (
            "delta = hybrid - record local Newton iterations; negative is useful"
        ),
        "features": FEATURES,
        "states": int(len(labels)),
        "counterfactual_all_states_delta": int(y.sum()),
        "model": {"type": "DecisionTreeRegressor", **TREE_KWARGS},
        "selection_rule": "tree prediction of delta < 0",
        "loocv_tree": {
            **selection_metrics(labels, tree_mask),
            "by_orientation": grouped_metrics(
                labels, tree_mask, "orientation"
            ),
            "by_family": grouped_metrics(labels, tree_mask, "family"),
            "folds": fold_trees,
        },
        "final_tree_structure": {
            "depth": int(final_model.get_depth()),
            "leaves": int(final_model.get_n_leaves()),
            "root_feature": FEATURES[int(final_model.tree_.feature[0])],
            "root_threshold": root_threshold,
            "all_negative_leaves_are_in_low_cosine_subtree": bool(
                all(
                    any(
                        rule["feature"] == "cos" and rule["op"] == "<="
                        for rule in leaf["rules"]
                    )
                    for leaf in paths
                    if leaf["prediction"] < 0
                )
            ),
            "leaf_rules": paths,
        },
        "deployed_distilled_rule": {
            "rule": f"cosine <= {COSINE_RULE_THRESHOLD}",
            "note": (
                "single-feature Fortran rule rounded conservatively below the "
                "final tree's root cosine split"
            ),
            **selection_metrics(labels, cosine_mask),
            "by_orientation": grouped_metrics(labels, cosine_mask, "orientation"),
        },
        "exact_final_root_cut": {
            "rule": f"cosine <= {root_threshold:.16g}",
            **selection_metrics(
                labels, labels.cos.to_numpy(float) <= root_threshold
            ),
        },
    }
    (OUT / "tree3_loocv.json").write_text(
        json.dumps(loocv, indent=2), encoding="utf-8"
    )

    external = pd.read_csv(OUT / "or008_external_predictions.csv")
    external_prediction = final_model.predict(external[FEATURES].to_numpy(float))
    external["tree3_pred_delta"] = external_prediction
    external.to_csv(OUT / "or008_tree3_predictions.csv", index=False)
    external_tree_mask = external_prediction < 0.0
    external_cosine_mask = (
        external[FEATURES].to_numpy(float)[:, 0] <= COSINE_RULE_THRESHOLD
    )
    external_result = {
        "scope": (
            "OR008 six trajectories excluded from gain-model fitting; "
            "offline features reconstructed from recorded ODB states"
        ),
        "tree": {
            "selection_rule": "tree prediction of delta < 0",
            **selection_metrics(external, external_tree_mask),
            "by_family": grouped_metrics(external, external_tree_mask, "family"),
        },
        "distilled_cosine_rule": {
            "rule": f"cosine <= {COSINE_RULE_THRESHOLD}",
            **selection_metrics(external, external_cosine_mask),
            "by_family": grouped_metrics(external, external_cosine_mask, "family"),
        },
    }
    (OUT / "tree3_or008_external.json").write_text(
        json.dumps(external_result, indent=2), encoding="utf-8"
    )
    summary = {
        "tree3_loocv": loocv["loocv_tree"],
        "cosine_rule_loocv": loocv["deployed_distilled_rule"],
        "exact_final_root_cut": loocv["exact_final_root_cut"],
        "tree3_or008": external_result["tree"],
        "cosine_rule_or008": external_result["distilled_cosine_rule"],
        "final_root_threshold": root_threshold,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
