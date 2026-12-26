"""Analyze the development and frozen final sparse-residual studies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sparse_residual_2026"
SEED = 20261226
DRAWS = 10000


def bootstrap_sum(values, groups=None):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        draws[i] = values[rng.integers(0, len(values), len(values))].sum()
    answer = {
        "seed": SEED,
        "draws": DRAWS,
        "trajectory_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }
    if groups is not None:
        grouped = {}
        for value, group in zip(values, groups):
            grouped[group] = grouped.get(group, 0.0) + value
        cluster_values = np.asarray(list(grouped.values()), dtype=float)
        rng = np.random.default_rng(SEED)
        draws = np.empty(DRAWS)
        for i in range(DRAWS):
            draws[i] = cluster_values[
                rng.integers(0, len(cluster_values), len(cluster_values))
            ].sum()
        answer["orientation_cluster_ci95"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return answer


def wilson(failures, total, z=1.959963984540054):
    p = failures / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(
        p * (1 - p) / total + z * z / (4 * total * total)
    ) / den
    return [100 * max(0, centre - half), 100 * min(1, centre + half)]


def load_study(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    study = cfg["study"]
    data, completed = {}, {}
    for method in cfg["methods"]:
        out = OUT / study / method
        rr = json.loads((out / "run_results.json").read_text())["results"]
        completed[method] = [x["trajectory_id"] for x in rr if x["ok"]]
        data[method] = {
            pid: pd.read_csv(out / f"{pid}.csv").sort_values(["kinc", "npt"])
            for pid in completed[method]
        }
    return cfg, data, completed


def comparison(cfg, data, common, method, reference):
    deltas = [
        int(data[method][pid].local_iters.sum()
            - data[reference][pid].local_iters.sum())
        for pid in common
    ]
    meta = {x["trajectory_id"]: x for x in cfg["trajectories"]}
    total = int(sum(deltas))
    ref_total = int(sum(data[reference][pid].local_iters.sum() for pid in common))
    return {
        "method": method,
        "reference": reference,
        "paired_trajectories": len(common),
        "reference_local_iters": ref_total,
        "intervention_local_iters": ref_total + total,
        "delta_local_iters": total,
        "relative_percent": float(100 * total / ref_total) if ref_total else None,
        "trajectories_improved": int(sum(x < 0 for x in deltas)),
        "trajectories_worsened": int(sum(x > 0 for x in deltas)),
        "trajectories_unchanged": int(sum(x == 0 for x in deltas)),
        "best_trajectory_delta": int(min(deltas)),
        "worst_trajectory_delta": int(max(deltas)),
        "bootstrap": bootstrap_sum(deltas, [meta[p]["orientation_id"] for p in common]),
    }


def final_analysis():
    cfg = json.loads(
        (ROOT / "configs/sparse_residual_final_v1.json").read_text(encoding="utf-8")
    )
    study = cfg["study"]
    ids = [x["trajectory_id"] for x in cfg["trajectories"]]
    meta = {x["trajectory_id"]: x for x in cfg["trajectories"]}
    methods = list(cfg["methods"])
    data, completed = {}, {}
    for method in methods:
        out = OUT / study / method
        rr = json.loads((out / "run_results.json").read_text())["results"]
        completed[method] = [x["trajectory_id"] for x in rr if x["ok"]]
        data[method] = {
            pid: pd.read_csv(out / f"{pid}.csv").sort_values(["kinc", "npt"])
            for pid in completed[method]
        }
    common = [pid for pid in ids if all(pid in completed[m] for m in methods)]
    safety = {}
    for method in methods:
        failures = [pid for pid in ids if pid not in completed[method]]
        safety[method] = {
            "completed": len(completed[method]),
            "failures": failures,
            "failure_rate_percent": 100 * len(failures) / len(ids),
            "failure_rate_wilson95_percent": wilson(len(failures), len(ids)),
        }
    rows = []
    for pid in common:
        m = meta[pid]
        step = data["classical_step004"][pid]
        sparse = data["sparse_gate090_alpha075"][pid]
        active = sparse.used.to_numpy() == 1
        state_delta = sparse.local_iters.to_numpy() - step.local_iters.to_numpy()
        rows.append({
            "trajectory": pid, "family": m["family"],
            "orientation": m["orientation_id"],
            "activated_states": int(active.sum()),
            "activated_beneficial": int(((state_delta < 0) & active).sum()),
            "activated_harmful": int(((state_delta > 0) & active).sum()),
            "activated_equal": int(((state_delta == 0) & active).sum()),
            "sparse_minus_step_local_iters": int(state_delta.sum()),
            **{
                f"{method}_local_iters": int(data[method][pid].local_iters.sum())
                for method in methods
            },
        })
    pd.DataFrame(rows).to_csv(OUT / "final_by_trajectory.csv", index=False)

    activation = {"states": 0, "activated": 0, "beneficial": 0, "harmful": 0, "equal": 0}
    state_deltas = []
    for pid in common:
        step = data["classical_step004"][pid]
        sparse = data["sparse_gate090_alpha075"][pid]
        if not np.array_equal(
            step[["kinc", "npt"]].to_numpy(), sparse[["kinc", "npt"]].to_numpy()
        ):
            raise RuntimeError(f"accepted keys differ: {pid}")
        active = sparse.used.to_numpy() == 1
        delta = sparse.local_iters.to_numpy() - step.local_iters.to_numpy()
        state_deltas.append(delta)
        activation["states"] += len(delta)
        activation["activated"] += int(active.sum())
        activation["beneficial"] += int(((delta < 0) & active).sum())
        activation["harmful"] += int(((delta > 0) & active).sum())
        activation["equal"] += int(((delta == 0) & active).sum())
    all_state_delta = np.concatenate(state_deltas)
    activation.update({
        "coverage_percent": 100 * activation["activated"] / activation["states"],
        "inactive_changed_states": int(
            ((all_state_delta != 0) & ~np.concatenate([
                data["sparse_gate090_alpha075"][pid].used.to_numpy() == 1
                for pid in common
            ])).sum()
        ),
        "inactive_delta_local_iters": int(
            all_state_delta[~np.concatenate([
                data["sparse_gate090_alpha075"][pid].used.to_numpy() == 1
                for pid in common
            ])].sum()
        ),
        "hindsight_paired_state_oracle_delta": int(
            np.minimum(all_state_delta, 0).sum()
        ),
        "hindsight_headroom_over_deployed_delta": int(
            all_state_delta.sum() - np.minimum(all_state_delta, 0).sum()
        ),
        "oracle_note": (
            "post hoc sum of observed per-state negative paired differences; "
            "not executable and ignores trajectory feedback"
        ),
    })
    comparisons = {}
    for reference in ["persistence", "classical_step004"]:
        comparisons[reference] = [
            comparison(cfg, data, common, m, reference) for m in methods
        ]
    sparse_direct = []
    for reference in methods:
        if reference == "sparse_gate090_alpha075":
            continue
        deltas = [
            int(data["sparse_gate090_alpha075"][pid].local_iters.sum()
                - data[reference][pid].local_iters.sum())
            for pid in common
        ]
        sparse_direct.append({
            "contrast": "sparse minus reference; negative favors sparse",
            "reference": reference,
            "delta_local_iters": int(sum(deltas)),
            "trajectories_sparse_better": int(sum(x < 0 for x in deltas)),
            "trajectories_sparse_worse": int(sum(x > 0 for x in deltas)),
            "trajectories_equal": int(sum(x == 0 for x in deltas)),
            "bootstrap": bootstrap_sum(
                deltas, [meta[p]["orientation_id"] for p in common]
            ),
        })
    return {
        "protocol": cfg["version"],
        "frozen_utc": cfg["frozen_utc"],
        "trajectories": len(ids),
        "common_paired_trajectories": len(common),
        "common_ids": common,
        "safety": safety,
        "comparisons_vs_persistence": comparisons["persistence"],
        "comparisons_vs_strong_base": comparisons["classical_step004"],
        "sparse_direct_contrasts": sparse_direct,
        "sparse_vs_step_state_activation": activation,
    }


def timing_analysis():
    path = OUT / "timing_v1/timing_by_trajectory.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    answer = {"pairs": len(d)}
    for name, column in [
        ("wall_seconds", "wall_difference_s"),
        ("wall_percent", "wall_difference_percent"),
        ("abaqus_cpu_seconds", "cpu_difference_s"),
        ("abaqus_cpu_percent", "cpu_difference_percent"),
    ]:
        values = d[column].dropna().to_numpy(float)
        rng = np.random.default_rng(SEED)
        boot = np.empty(DRAWS)
        for i in range(DRAWS):
            boot[i] = values[rng.integers(0, len(values), len(values))].mean()
        answer[name] = {
            "mean_difference": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "median_difference": float(np.median(values)),
            "bootstrap95_mean": np.quantile(boot, [0.025, 0.975]).tolist(),
            "positive": int((values > 0).sum()),
            "negative": int((values < 0).sum()),
            "zero": int((values == 0).sum()),
        }
    answer["classical_mean_wall_s"] = float(d.classical_wall_s.mean())
    answer["sparse_mean_wall_s"] = float(d.sparse_wall_s.mean())
    answer["classical_mean_abaqus_cpu_s"] = float(d.classical_abaqus_cpu_s.mean())
    answer["sparse_mean_abaqus_cpu_s"] = float(d.sparse_abaqus_cpu_s.mean())
    return answer


def profile_analysis():
    root = OUT / "profile_v1/profile_sparse"
    main = OUT / "final_v1/sparse_gate090_alpha075"
    rows = []
    for path in sorted(root.glob("FV1_*.csv")):
        pid = path.stem
        d = pd.read_csv(path)
        m = pd.read_csv(main / f"{pid}.csv")
        match = bool(
            np.array_equal(d.local_iters.to_numpy(), m.local_iters.to_numpy())
        )
        rows.append({
            "trajectory": pid, "iterations_match_main": match,
            "active": int(d.used.sum()),
            "gate_us": float(d.gate_us.sum()),
            "feature_us": float(d.feature_us.sum()),
            "network_us": float(d.net_us.sum()),
            "rotate_us": float(d.post_us.sum()),
        })
    frame = pd.DataFrame(rows)
    sums = {
        key: float(frame[key].sum())
        for key in ["gate_us", "feature_us", "network_us", "rotate_us"]
    }
    return {
        "runs": len(frame),
        "all_iterations_match_main": bool(frame.iterations_match_main.all()),
        "activated_calls": int(frame.active.sum()),
        "clock_resolution_note": "system_clock reported quanta of 1 ms; sub-millisecond totals round to zero",
        "sum_recorded_microseconds": sums,
        "mean_recorded_total_ms_per_run": float(sum(sums.values()) / 1000 / len(frame)),
        "by_run": frame.to_dict(orient="records"),
    }


def development_analysis():
    # Base selection is spread over two study tags; record all 20 completed paths.
    base_cfg, base_data, base_done = load_study(
        ROOT / "configs/sparse_residual_dev_base_v1.json"
    )
    common = base_done["classic_beta050"]
    base_totals = {
        m: int(sum(base_data[m][p].local_iters.sum() for p in common))
        for m in base_done
    }
    step_cfg, step_data, step_done = load_study(
        ROOT / "configs/sparse_residual_dev_step_v1.json"
    )
    step_totals = {
        m: int(sum(step_data[m][p].local_iters.sum() for p in common))
        for m in step_done
    }
    residual_cfg, residual_data, residual_done = load_study(
        ROOT / "configs/sparse_residual_dev_residual_v1.json"
    )
    gate_cfg, gate_data, gate_done = load_study(
        ROOT / "configs/sparse_residual_dev_utility_gate_v1.json"
    )
    bins = {}
    for label, condition in [
        ("deep_c_le_0p90", lambda c: c <= 0.90),
        ("near_threshold_0p90_to_0p99", lambda c: (c > 0.90) & (c <= 0.99)),
    ]:
        deltas = []
        for pid in common:
            base = step_data["classic_step_size004"][pid]
            residual = residual_data["res_step004_alpha050"][pid]
            active = residual.used.to_numpy() == 1
            cos = residual.cosine.to_numpy()
            chosen = active & condition(cos)
            delta = residual.local_iters.to_numpy() - base.local_iters.to_numpy()
            deltas.append(delta[chosen])
        values = np.concatenate(deltas)
        bins[label] = {
            "activations": int(len(values)),
            "delta_local_iters": int(values.sum()),
            "beneficial": int((values < 0).sum()),
            "harmful": int((values > 0).sum()),
            "unchanged": int((values == 0).sum()),
        }
    return {
        "paired_trajectories": len(common),
        "base_selection_local_iters": {**base_totals, **step_totals},
        "residual_alpha_local_iters": {
            m: int(sum(residual_data[m][p].local_iters.sum() for p in common))
            for m in residual_done
        },
        "utility_gate_local_iters": {
            m: int(sum(gate_data[m][p].local_iters.sum() for p in common))
            for m in gate_done
        },
        "selected_base": "classic_step_size004",
        "selected_gate_scale": "alpha=0.75 at cosine<=0.90",
        "alpha050_paired_utility_bins": bins,
    }


def main():
    model_metrics = json.loads(
        (ROOT / "models/sparse_residual_2026/"
         "mlp_step004_h24_seed20261226/metrics.json").read_text()
    )
    summary = {
        "model": model_metrics,
        "development": development_analysis(),
        "final": final_analysis(),
        "timing": timing_analysis(),
        "profile": profile_analysis(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "development": summary["development"],
        "final_activation": summary["final"]["sparse_vs_step_state_activation"],
        "timing": {
            k: v for k, v in (summary["timing"] or {}).items()
            if k.startswith(("wall", "abaqus"))
        },
        "profile_recorded_us": summary["profile"]["sum_recorded_microseconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
