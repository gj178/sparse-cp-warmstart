"""Audit adaptive schedules and summarize the fixed-grid gated replication.

The first aggressive-increment experiment requested a maximum increment but
left Abaqus automatic incrementation active.  On a few variable-amplitude
paths, record and intervention runs accepted different increment schedules.
Those totals remain valid solver-level outcomes, but they are not paired
same-state counterfactuals.  The pre-registered N=72 experiment requests a
constant increment and is accepted as a paired experiment only where the
accepted (kinc, npt) keys agree exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "large_increment_v3"
COHORT = OUT / "cohort"
CFG = json.loads(
    (
        ROOT / "configs" / "independent_online_v3_calibration.json"
    ).read_text(encoding="utf-8")
)
TRAJECTORIES = CFG["trajectories"]
BOOTSTRAP_SEED = 20261226
BOOTSTRAP_DRAWS = 10000


def bootstrap_delta(rows):
    values = np.asarray([row["delta_iters"] for row in rows], dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.asarray(
        [
            values[rng.integers(0, len(values), len(values))].sum()
            for _ in range(BOOTSTRAP_DRAWS)
        ]
    )
    return {
        "method": (
            f"trajectory percentile bootstrap; seed={BOOTSTRAP_SEED}; "
            f"draws={BOOTSTRAP_DRAWS}"
        ),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def aggregate(rows):
    base = sum(row["baseline_local_iters"] for row in rows)
    intervention = sum(row["intervention_local_iters"] for row in rows)
    delta = [row["delta_iters"] for row in rows]
    return {
        "trajectories": len(rows),
        "states_baseline": sum(row["states_baseline"] for row in rows),
        "states_intervention": sum(row["states_intervention"] for row in rows),
        "coverage_percent": float(
            100.0
            * sum(row["accepted_states"] for row in rows)
            / max(1, sum(row["states_intervention"] for row in rows))
        ),
        "accepted_states": sum(row["accepted_states"] for row in rows),
        "baseline_local_iters": int(base),
        "intervention_local_iters": int(intervention),
        "delta_iters": int(intervention - base),
        "relative_percent": float(100.0 * (intervention - base) / base),
        "trajectories_improved": int(sum(value < 0 for value in delta)),
        "trajectories_worsened": int(sum(value > 0 for value in delta)),
        "trajectories_unchanged": int(sum(value == 0 for value in delta)),
        "best_delta_iters": int(min(delta)),
        "worst_delta_iters": int(max(delta)),
        **bootstrap_delta(rows),
    }


def by_family(rows):
    result = []
    for family in sorted({row["family"] for row in rows}):
        group = [row for row in rows if row["family"] == family]
        result.append(
            {
                "family": family,
                "trajectories": len(group),
                "accepted_states": sum(
                    row["accepted_states"] for row in group
                ),
                "baseline_local_iters": sum(
                    row["baseline_local_iters"] for row in group
                ),
                "intervention_local_iters": sum(
                    row["intervention_local_iters"] for row in group
                ),
                "delta_iters": sum(row["delta_iters"] for row in group),
            }
        )
    return result


def row_from_frames(record, intervention, meta):
    base_keys = list(zip(record.kinc, record.npt))
    intervention_keys = list(zip(intervention.kinc, intervention.npt))
    aligned = base_keys == intervention_keys
    base_sum = int(record.local_iters.sum())
    intervention_sum = int(intervention.local_iters.sum())
    accepted = (
        intervention.accept.to_numpy(int).astype(bool)
        if "accept" in intervention
        else np.zeros(len(intervention), dtype=bool)
    )
    row = {
        "trajectory": meta["trajectory_id"],
        "family": meta["family"],
        "orientation": meta["orientation_id"],
        "schedule_aligned": bool(aligned),
        "increments_baseline": int(record.kinc.nunique()),
        "increments_intervention": int(intervention.kinc.nunique()),
        "states_baseline": int(len(record)),
        "states_intervention": int(len(intervention)),
        "accepted_states": int(accepted.sum()),
        "baseline_local_iters": base_sum,
        "intervention_local_iters": intervention_sum,
        "delta_iters": intervention_sum - base_sum,
        "relative_percent": float(
            100.0 * (intervention_sum - base_sum) / base_sum
        ),
    }
    if aligned:
        delta = (
            intervention.local_iters.to_numpy(int)
            - record.local_iters.to_numpy(int)
        )
        row.update(
            {
                "improved_states": int((delta < 0).sum()),
                "worsened_states": int((delta > 0).sum()),
                "unchanged_states": int((delta == 0).sum()),
                "accepted_delta_iters": int(delta[accepted].sum()),
                "rejected_delta_iters": int(delta[~accepted].sum()),
                "accepted_beneficial_states": int(
                    ((delta < 0) & accepted).sum()
                ),
                "accepted_harmful_states": int(
                    ((delta > 0) & accepted).sum()
                ),
                "accepted_unchanged_states": int(
                    ((delta == 0) & accepted).sum()
                ),
            }
        )
    return row


def adaptive_arm(n, arm):
    rows = []
    for meta in TRAJECTORIES:
        pid = meta["trajectory_id"]
        record = pd.read_csv(
            COHORT / "v3seed24e300" / f"N{n}_record_{pid}.csv"
        ).sort_values(["kinc", "npt"])
        folder, kind = (
            ("v3seed24e300", "hybrid")
            if arm == "unconditional"
            else ("gated_v3_cos", "hybrid")
        )
        intervention = pd.read_csv(
            COHORT / folder / f"N{n}_{kind}_{pid}.csv"
        ).sort_values(["kinc", "npt"])
        if arm == "unconditional":
            intervention = intervention.assign(accept=1)
        rows.append(row_from_frames(record, intervention, meta))
    aligned = [row for row in rows if row["schedule_aligned"]]
    mismatched = [row for row in rows if not row["schedule_aligned"]]
    return {
        "scope": (
            "Abaqus automatic incrementation remained active; raw delta is the "
            "total solver outcome, while aligned_subset is paired on accepted "
            "(kinc, npt) keys"
        ),
        "raw_all_trajectories": aggregate(rows),
        "schedule_aligned_trajectories": len(aligned),
        "aligned_subset": aggregate(aligned),
        "schedule_mismatch_count": len(mismatched),
        "schedule_mismatch_trajectories": mismatched,
        "by_trajectory": rows,
    }


def fixed_arm(n, record_tag, gated_tag, status):
    record_runs = {
        run["id"]: run
        for run in json.loads(
            (COHORT / record_tag / "results_record.json").read_text(
                encoding="utf-8"
            )
        )
    }
    gated_runs = {
        run["id"]: run
        for run in json.loads(
            (COHORT / gated_tag / "results_hybrid.json").read_text(
                encoding="utf-8"
            )
        )
    }
    rows = []
    failures = []
    for meta in TRAJECTORIES:
        pid = meta["trajectory_id"]
        record_ok = bool(record_runs[pid]["ok"])
        gated_ok = bool(gated_runs[pid]["ok"])
        if not (record_ok and gated_ok):
            failures.append(
                {
                    "trajectory": pid,
                    "family": meta["family"],
                    "orientation": meta["orientation_id"],
                    "record_ok": record_ok,
                    "gated_ok": gated_ok,
                    "class": (
                        "both_failed"
                        if not record_ok and not gated_ok
                        else "record_failed_gated_completed"
                        if not record_ok
                        else "record_completed_gated_failed"
                    ),
                }
            )
            continue
        record = pd.read_csv(
            COHORT / record_tag / f"N{n}_record_{pid}.csv"
        ).sort_values(["kinc", "npt"])
        gated = pd.read_csv(
            COHORT / gated_tag / f"N{n}_hybrid_{pid}.csv"
        ).sort_values(["kinc", "npt"])
        if len(record) != 8 * n or len(gated) != 8 * n:
            raise RuntimeError(
                f"fixed N={n} {pid}: successful run has unexpected row count"
            )
        row = row_from_frames(record, gated, meta)
        if not row["schedule_aligned"]:
            raise RuntimeError(
                f"fixed N={n} {pid}: completed pair is not state-aligned"
            )
        rows.append(row)
    return {
        "scope": (
            "constant-grid control; v3 seed24 record versus compiled "
            "cosine<=0.99 gate; aggregate includes complete paired trajectories only"
        ),
        "status": status,
        "n_requested_increments": n,
        "record_completed": int(sum(run["ok"] for run in record_runs.values())),
        "gated_completed": int(sum(run["ok"] for run in gated_runs.values())),
        "complete_pairs": len(rows),
        "schedule_aligned_complete_pairs": int(
            sum(row["schedule_aligned"] for row in rows)
        ),
        "incomplete_trajectories": failures,
        "total": aggregate(rows),
        "by_family": by_family(rows),
        "by_trajectory": rows,
    }


def main():
    result = {
        "sign_convention": (
            "delta_iters = intervention - record; negative means fewer local "
            "Newton iterations"
        ),
        "adaptive": {
            str(n): {
                arm: adaptive_arm(n, arm)
                for arm in ("unconditional", "gated")
            }
            for n in (40, 60)
        },
        "fixed72": fixed_arm(
            72,
            "fixed72_record",
            "fixed72_gated",
            "pre-registered constant-grid control",
        ),
        "fixed96": fixed_arm(
            96,
            "fixed96_record",
            "fixed96_gated",
            "escalation grid frozen after observing N=72 nonconvergence",
        ),
    }
    target = OUT / "cohort" / "schedule_aware_summary.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for n in (72, 96):
        pd.DataFrame(result[f"fixed{n}"]["by_trajectory"]).to_csv(
            OUT / "cohort" / f"fixed{n}_by_trajectory.csv", index=False
        )
    for n in (40, 60):
        for arm in ("unconditional", "gated"):
            block = result["adaptive"][str(n)][arm]
            print(
                "adaptive",
                n,
                arm,
                "raw",
                block["raw_all_trajectories"]["delta_iters"],
                "aligned n",
                block["schedule_aligned_trajectories"],
                "aligned delta",
                block["aligned_subset"]["delta_iters"],
                "mismatch",
                [
                    (row["trajectory"], row["delta_iters"])
                    for row in block["schedule_mismatch_trajectories"]
                ],
            )
    for n in (72, 96):
        block = result[f"fixed{n}"]
        print(f"fixed{n}", json.dumps(block["total"], indent=2))
        print(f"fixed{n} incomplete", block["incomplete_trajectories"])
        print(f"fixed{n} families", json.dumps(block["by_family"], indent=2))


if __name__ == "__main__":
    main()
