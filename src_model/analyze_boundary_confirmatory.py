"""Pre-specified analysis of the frozen fixed-N96 confirmatory cohort.

All methods are compared with the same persistence run on identical accepted
(kinc, npt) keys.  Failed/incomplete solvers remain in the safety table and
are not silently replaced.  Multi-seed neural results are reported per seed;
the across-seed summary is descriptive because the five fits are paired on
the same trajectories but are not five independent datasets.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "boundary_confirmatory_fixed96_v1.json"
OUTROOT = ROOT / "results" / "boundary_method_2026" / "confirmatory"
RESULT = ROOT / "results" / "boundary_method_2026"
METHODS = [
    "classical_beta100",
    "classical_beta050",
    "neural_seed20261224",
    "neural_seed20261225",
    "neural_seed20261226",
    "neural_seed20261227",
    "neural_seed20261228",
]
SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]
SEED = 20261226
DRAWS = 10000


def load_run(method):
    path = OUTROOT / method / "run_results.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return {row["trajectory_id"]: row for row in json.loads(path.read_text())}


def read_log(method, pid, expected):
    path = OUTROOT / method / f"{pid}.csv"
    df = pd.read_csv(path).sort_values(["kinc", "npt"], kind="stable")
    needed = {
        "mode", "kinc", "kstep", "noel", "npt", "accept", "used",
        "stdmax", "delta1", "delta2", "delta3", "delta4", "delta5",
        "delta6", "local_iters", "gain_pred",
    }
    if set(df.columns) != needed or len(df) != expected:
        raise RuntimeError(f"{method}/{pid}: malformed log {len(df)} rows")
    if df.duplicated(["kinc", "npt"]).any():
        raise RuntimeError(f"{method}/{pid}: duplicate accepted state key")
    return df.reset_index(drop=True)


def wilson(failures, total, z=1.959963984540054):
    if total == 0:
        return [None, None]
    p = failures / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [float(100 * max(0, centre - half)), float(100 * min(1, centre + half))]


def bootstrap(deltas, orientations):
    values = np.asarray(deltas, float)
    groups = defaultdict(float)
    for val, ori in zip(values, orientations):
        groups[ori] += val
    cluster_values = np.asarray(list(groups.values()), float)
    rng = np.random.default_rng(SEED)
    traj = np.empty(DRAWS)
    for i in range(DRAWS):
        traj[i] = values[rng.integers(0, len(values), len(values))].sum()
    rng = np.random.default_rng(SEED)
    cluster = np.empty(DRAWS)
    for i in range(DRAWS):
        cluster[i] = cluster_values[
            rng.integers(0, len(cluster_values), len(cluster_values))
        ].sum()
    return {
        "seed": SEED,
        "draws": DRAWS,
        "trajectory_ci95": np.quantile(traj, [0.025, 0.975]).tolist(),
        "orientation_cluster_ci95": np.quantile(cluster, [0.025, 0.975]).tolist(),
    }


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    n = int(cfg["grid"]["requested_increments"])
    expected = 8 * n
    metas = cfg["trajectories"]
    pids = [r["trajectory_id"] for r in metas]
    meta = {r["trajectory_id"]: r for r in metas}
    base_runs = load_run("persistence")
    baseline = {}
    for pid in pids:
        run = base_runs[pid]
        baseline[pid] = read_log("persistence", pid, expected) if run["completed"] else None

    analyses = {}
    all_rows = []
    for method in METHODS:
        runs = load_run(method)
        rows = []
        safety = []
        for pid in pids:
            m = meta[pid]
            run = runs[pid]
            base_ok = baseline[pid] is not None
            method_ok = run["completed"]
            reason = None
            if not base_ok and not method_ok:
                reason = "baseline_and_intervention_incomplete"
            elif not base_ok:
                reason = "baseline_incomplete"
            elif not method_ok:
                reason = "intervention_incomplete"
            elif run["logged_states"] != expected:
                reason = "malformed_intervention_log"
            # A completed intervention with the wrong row count becomes a failure.
            if reason is not None:
                safety.append({
                    "trajectory": pid, "family": m["family"],
                    "orientation": m["orientation_id"], "reason": reason,
                    "baseline_completed": base_ok,
                    "intervention_completed": method_ok,
                    "logged_states": run["logged_states"],
                })
                continue
            try:
                df = read_log(method, pid, expected)
            except Exception:
                safety.append({
                    "trajectory": pid, "family": m["family"],
                    "orientation": m["orientation_id"],
                    "reason": "malformed_intervention_log",
                    "baseline_completed": True,
                    "intervention_completed": True,
                    "logged_states": run["logged_states"],
                })
                continue
            base = baseline[pid]
            if not np.array_equal(
                base[["kinc", "npt"]].to_numpy(), df[["kinc", "npt"]].to_numpy()
            ):
                safety.append({
                    "trajectory": pid, "family": m["family"],
                    "orientation": m["orientation_id"],
                    "reason": "accepted_state_keys_differ",
                    "baseline_completed": True,
                    "intervention_completed": True,
                    "logged_states": len(df),
                })
                continue
            base_iters = base.local_iters.to_numpy(int)
            new_iters = df.local_iters.to_numpy(int)
            delta = new_iters - base_iters
            active = df.used.to_numpy(int).astype(bool)
            accepted = df.accept.to_numpy(int).astype(bool)
            # Neural gate logs accept/used identically; classical extrap uses
            # every state and is active on every row.
            if method.startswith("neural_"):
                if not np.array_equal(active, accepted):
                    raise RuntimeError(f"{method}/{pid}: accept != used")
            elif not active.all() or not accepted.all():
                raise RuntimeError(f"{method}/{pid}: classical rows not active")
            row = {
                "trajectory": pid, "family": m["family"],
                "orientation": m["orientation_id"],
                "baseline_local_iters": int(base_iters.sum()),
                "intervention_local_iters": int(new_iters.sum()),
                "delta_iters": int(delta.sum()),
                "relative_percent": float(100 * delta.sum() / base_iters.sum()),
                "states": int(len(df)),
                "activated_states": int(active.sum()),
                "coverage_percent": float(100 * active.mean()),
                "improved_states": int((delta < 0).sum()),
                "worsened_states": int((delta > 0).sum()),
                "unchanged_states": int((delta == 0).sum()),
                "activated_delta_iters": int(delta[active].sum()),
                "inactive_delta_iters": int(delta[~active].sum()),
                "activated_beneficial_states": int(((delta < 0) & active).sum()),
                "activated_harmful_states": int(((delta > 0) & active).sum()),
                "activated_unchanged_states": int(((delta == 0) & active).sum()),
            }
            rows.append(row)
            all_rows.append({"method": method, **row})

        completed = sum(bool(r["completed"]) for r in runs.values())
        incomplete_ids = [pid for pid in pids if not runs[pid]["completed"]]
        base_total = sum(r["baseline_local_iters"] for r in rows)
        new_total = sum(r["intervention_local_iters"] for r in rows)
        deltas = [r["delta_iters"] for r in rows]
        orientations = [r["orientation"] for r in rows]
        boot = bootstrap(deltas, orientations) if deltas else None
        by_family = []
        for family in sorted({r["family"] for r in rows}):
            group = [r for r in rows if r["family"] == family]
            by_family.append({
                "family": family, "paired_trajectories": len(group),
                "delta_iters": sum(r["delta_iters"] for r in group),
                "activated_states": sum(r["activated_states"] for r in group),
                "improved_trajectories": sum(r["delta_iters"] < 0 for r in group),
                "worsened_trajectories": sum(r["delta_iters"] > 0 for r in group),
                "equal_trajectories": sum(r["delta_iters"] == 0 for r in group),
            })
        by_orientation = []
        for ori in sorted({r["orientation"] for r in rows}):
            group = [r for r in rows if r["orientation"] == ori]
            by_orientation.append({
                "orientation": ori, "paired_trajectories": len(group),
                "delta_iters": sum(r["delta_iters"] for r in group),
                "improved_trajectories": sum(r["delta_iters"] < 0 for r in group),
                "worsened_trajectories": sum(r["delta_iters"] > 0 for r in group),
            })
        total_delta = new_total - base_total
        loo = []
        for omit in rows:
            loo.append({
                "omit": omit["trajectory"],
                "delta_without": total_delta - omit["delta_iters"],
            })
        top_abs = max(rows, key=lambda r: abs(r["delta_iters"])) if rows else None
        intervention_completed = sum(bool(r["completed"]) for r in runs.values())
        analyses[method] = {
            "method": method,
            "solver_completed": completed,
            "solver_incomplete_ids": incomplete_ids,
            "failure_rate_percent": float(100 * (len(pids) - completed) / len(pids)),
            "failure_rate_wilson95_percent": wilson(len(pids) - completed, len(pids)),
            "paired_complete_trajectories": len(rows),
            "excluded_from_paired": safety,
            "baseline_local_iters": int(base_total),
            "intervention_local_iters": int(new_total),
            "delta_iters": int(total_delta),
            "relative_percent": float(100 * total_delta / base_total) if base_total else None,
            "trajectories_improved": int(sum(x < 0 for x in deltas)),
            "trajectories_worsened": int(sum(x > 0 for x in deltas)),
            "trajectories_unchanged": int(sum(x == 0 for x in deltas)),
            "best_delta_iters": int(min(deltas)) if deltas else None,
            "worst_delta_iters": int(max(deltas)) if deltas else None,
            "states_baseline": int(sum(r["states"] for r in rows)),
            "states_intervention": int(sum(r["states"] for r in rows)),
            "activated_states": int(sum(r["activated_states"] for r in rows)),
            "activated_coverage_percent": float(
                100 * sum(r["activated_states"] for r in rows)
                / max(1, sum(r["states"] for r in rows))
            ) if rows else None,
            "activated_beneficial_states": int(sum(r["activated_beneficial_states"] for r in rows)),
            "activated_harmful_states": int(sum(r["activated_harmful_states"] for r in rows)),
            "activated_unchanged_states": int(sum(r["activated_unchanged_states"] for r in rows)),
            "activated_delta_iters": int(sum(r["activated_delta_iters"] for r in rows)),
            "inactive_delta_iters": int(sum(r["inactive_delta_iters"] for r in rows)),
            "bootstrap": boot,
            "largest_absolute_trajectory": (
                {"trajectory": top_abs["trajectory"], "delta_iters": top_abs["delta_iters"]}
                if top_abs else None
            ),
            "leave_one_trajectory_out_min_delta": int(min(x["delta_without"] for x in loo)) if loo else None,
            "leave_one_trajectory_out_max_delta": int(max(x["delta_without"] for x in loo)) if loo else None,
            "leave_one_out_all_still_negative": bool(all(x["delta_without"] < 0 for x in loo)),
            "leave_one_out": loo,
            "by_family": by_family,
            "by_orientation": by_orientation,
            "by_trajectory": rows,
        }

    # Across-seed summaries: descriptive only; all five seeds are reported.
    ns = [f"neural_seed{seed}" for seed in SEEDS]
    neural_totals = np.array([analyses[m]["delta_iters"] for m in ns], float)
    neural_rel = np.array([analyses[m]["relative_percent"] for m in ns], float)
    per_traj = {}
    for pid in pids:
        vals = []
        for m in ns:
            found = [r for r in analyses[m]["by_trajectory"] if r["trajectory"] == pid]
            if found:
                vals.append(found[0]["delta_iters"])
        if vals:
            per_traj[pid] = {
                "paired_seeds": len(vals),
                "mean_delta_iters": float(np.mean(vals)),
                "sample_sd_delta_iters": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "seeds_improved": int(sum(x < 0 for x in vals)),
                "min_delta_iters": int(min(vals)),
                "max_delta_iters": int(max(vals)),
            }
    ns_summary = {
        "scope": "five paired model seeds on identical trajectories; seeds are a sensitivity dimension, not independent datasets",
        "per_seed_delta_iters": neural_totals.tolist(),
        "mean_delta_iters": float(neural_totals.mean()),
        "sample_sd_delta_iters": float(neural_totals.std(ddof=1)),
        "per_seed_relative_percent": neural_rel.tolist(),
        "mean_relative_percent": float(neural_rel.mean()),
        "sample_sd_relative_percent": float(neural_rel.std(ddof=1)),
        "seeds_with_negative_total": int((neural_totals < 0).sum()),
        "activated_states_per_seed": [analyses[m]["activated_states"] for m in ns],
        "activated_harmful_states_per_seed": [analyses[m]["activated_harmful_states"] for m in ns],
        "activated_beneficial_states_per_seed": [analyses[m]["activated_beneficial_states"] for m in ns],
        "per_trajectory": per_traj,
    }

    # Head-to-head descriptive comparison with the better classical control.
    # These five contrasts use the same 20 paired completions as the primary
    # table. Positive values mean that the neural method required more local
    # iterations than damped extrapolation. They are reported in full as
    # secondary, unadjusted descriptive contrasts; the frozen protocol does
    # not define a multiplicity-adjusted neural-versus-classical superiority
    # test.
    classical_best = min(
        ("classical_beta100", "classical_beta050"),
        key=lambda m: analyses[m]["delta_iters"],
    )
    head = []
    for m in ns:
        a = {r["trajectory"]: r for r in analyses[m]["by_trajectory"]}
        c = {r["trajectory"]: r for r in analyses[classical_best]["by_trajectory"]}
        common = sorted(set(a) & set(c))
        diffs = [a[p]["intervention_local_iters"] - c[p]["intervention_local_iters"] for p in common]
        diff_boot = bootstrap(
            diffs, [meta[p]["orientation_id"] for p in common]
        ) if common else None
        head.append({
            "seed": int(m.split("seed")[1]),
            "classical_reference": classical_best,
            "common_trajectories": len(common),
            "contrast": "neural minus classical; positive means more local iterations for the neural method",
            "analysis_role": "secondary descriptive contrast; not a confirmatory superiority claim",
            "neural_minus_classical_local_iters": int(sum(diffs)),
            "trajectories_neural_better": int(sum(x < 0 for x in diffs)),
            "trajectories_neural_worse": int(sum(x > 0 for x in diffs)),
            "descriptive_bootstrap": diff_boot,
            "multiple_comparisons": (
                "all five seeds are reported; no multiplicity adjustment is "
                "used to claim superiority when the unadjusted intervals cross zero"
            ),
            "by_trajectory": [
                {"trajectory": p, "neural_minus_classical_iters": int(d)}
                for p, d in zip(common, diffs)
            ],
        })

    summary = {
        "protocol": cfg["version"],
        "frozen_utc": cfg["frozen_utc"],
        "sign_convention": "delta = intervention - persistence; negative is fewer local Newton iterations",
        "baseline": {
            "method": "persistence",
            "solver_completed": sum(v is not None for v in baseline.values()),
            "incomplete_ids": [p for p, v in baseline.items() if v is None],
            "local_iters": int(sum(v.local_iters.sum() for v in baseline.values() if v is not None)),
            "states": int(sum(len(v) for v in baseline.values() if v is not None)),
        },
        "methods": analyses,
        "neural_across_seed": ns_summary,
        "neural_vs_best_classical_descriptive": head,
    }
    RESULT.mkdir(parents=True, exist_ok=True)
    (RESULT / "confirmatory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(RESULT / "confirmatory_by_trajectory.csv", index=False)
    print(json.dumps({
        "baseline": summary["baseline"],
        "methods": {
            m: {
                "completed": a["solver_completed"],
                "paired": a["paired_complete_trajectories"],
                "delta": a["delta_iters"],
                "relative_percent": a["relative_percent"],
                "ci": a["bootstrap"]["trajectory_ci95"] if a["bootstrap"] else None,
                "activated": a["activated_states"],
                "harmful": a["activated_harmful_states"],
            } for m, a in analyses.items()
        },
        "neural_across_seed": ns_summary,
        "neural_vs_best_classical": [
            {k: v for k, v in row.items() if k != "by_trajectory"} for row in head
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
