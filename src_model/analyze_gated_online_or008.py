"""Audit the compiled cosine gate against the paired OR008 record run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gated_online_v3"


def main():
    reference = json.loads(
        (
            ROOT
            / "results"
            / "online_consistent_v3"
            / "v3e300_online_summary.json"
        ).read_text(encoding="utf-8")
    )
    family = {
        row["trajectory"]: row["family"] for row in reference["by_trajectory"]
    }
    runs = json.loads((OUT / "run_results.json").read_text(encoding="utf-8"))
    assert len(runs) == 6 and all(run["ok"] for run in runs)
    offline = pd.read_csv(
        ROOT / "results" / "gain_gate_v3" / "or008_tree3_predictions.csv"
    )

    rows = []
    accepted_deltas = []
    all_deltas = []
    concordance = {
        "offline_only": 0,
        "online_only": 0,
        "both": 0,
        "neither": 0,
        "max_abs_cosine_difference": 0.0,
        "sum_abs_cosine_difference": 0.0,
        "compared_states": 0,
    }
    for run in runs:
        pid = run["id"]
        if pid == "FV1_0641":
            record_path = (
                ROOT
                / "results"
                / "corrected_symmetry_v2"
                / "online_single_seed20261224_FV1_0641_record.csv"
            )
        else:
            record_path = (
                ROOT / "results" / "online_crosspath" / f"record_{pid}.csv"
            )
        record = pd.read_csv(record_path).sort_values(["kinc", "npt"])
        gated = pd.read_csv(OUT / f"gated2_{pid}.csv").sort_values(
            ["kinc", "npt"]
        )
        off = offline[offline.trajectory == pid].sort_values(
            ["kinc", "npt"]
        )
        assert np.array_equal(
            record[["kinc", "npt"]].to_numpy(),
            gated[["kinc", "npt"]].to_numpy(),
        )
        assert np.array_equal(
            gated[["kinc", "npt"]].to_numpy(),
            off[["kinc", "npt"]].to_numpy(),
        )
        assert len(record) == len(gated)
        accept = gated.accept.to_numpy(int).astype(bool)
        used = gated.used.to_numpy(int).astype(bool)
        assert np.array_equal(accept, used)
        assert np.array_equal(accept, gated.gain_pred.to_numpy(float) <= 0.99)
        offline_accept = off.cos.to_numpy(float) <= 0.99
        absolute_cosine_difference = np.abs(
            gated.gain_pred.to_numpy(float) - off.cos.to_numpy(float)
        )
        concordance["offline_only"] += int(
            np.sum(offline_accept & ~accept)
        )
        concordance["online_only"] += int(np.sum(~offline_accept & accept))
        concordance["both"] += int(np.sum(offline_accept & accept))
        concordance["neither"] += int(np.sum(~offline_accept & ~accept))
        concordance["max_abs_cosine_difference"] = max(
            concordance["max_abs_cosine_difference"],
            float(absolute_cosine_difference.max()),
        )
        concordance["sum_abs_cosine_difference"] += float(
            absolute_cosine_difference.sum()
        )
        concordance["compared_states"] += int(len(gated))
        delta = gated.local_iters.to_numpy(int) - record.local_iters.to_numpy(int)
        accepted_deltas.extend(delta[accept].tolist())
        all_deltas.extend(delta.tolist())
        rows.append(
            {
                "trajectory": pid,
                "family": family[pid],
                "states": int(len(gated)),
                "accepted_states": int(accept.sum()),
                "offline_cosine_rule_accepts": int(offline_accept.sum()),
                "offline_and_online_both_accept": int(
                    np.sum(offline_accept & accept)
                ),
                "coverage_percent": float(100.0 * accept.mean()),
                "baseline_local_iters": int(record.local_iters.sum()),
                "gated_local_iters": int(gated.local_iters.sum()),
                "delta_iters": int(delta.sum()),
                "relative_percent": float(
                    100.0 * delta.sum() / record.local_iters.sum()
                ),
                "improved_states": int((delta < 0).sum()),
                "worsened_states": int((delta > 0).sum()),
                "unchanged_states": int((delta == 0).sum()),
            }
        )

    by_family = []
    for name in sorted({row["family"] for row in rows}):
        group = [row for row in rows if row["family"] == name]
        base = sum(row["baseline_local_iters"] for row in group)
        gated = sum(row["gated_local_iters"] for row in group)
        by_family.append(
            {
                "family": name,
                "trajectories": len(group),
                "accepted_states": sum(row["accepted_states"] for row in group),
                "baseline_local_iters": base,
                "gated_local_iters": gated,
                "delta_iters": gated - base,
            }
        )

    accepted = np.asarray(accepted_deltas, dtype=int)
    all_delta = np.asarray(all_deltas, dtype=int)
    concordance["mean_abs_cosine_difference"] = float(
        concordance.pop("sum_abs_cosine_difference")
        / concordance["compared_states"]
    )
    baseline_total = sum(row["baseline_local_iters"] for row in rows)
    gated_total = sum(row["gated_local_iters"] for row in rows)
    result = {
        "scope": (
            "six OR008 validation trajectories; compiled v3 cosine<=0.99 gate; "
            "live DSTRAN features; identical record baseline"
        ),
        "implementation": {
            "gate": "cosine between successive live strain-increment tensors <= 0.99",
            "first_state_cosine": 1.0,
            "decides_prediction_use_before_GRU_completion": True,
            "full_gru_recurrence_updated_on_rejected_states": True,
        },
        "all_jobs_successful": True,
        "trajectories": len(rows),
        "states": len(all_delta),
        "accepted_states": int(accepted.size),
        "coverage_percent": float(100.0 * accepted.size / all_delta.size),
        "accepted_beneficial_states": int((accepted < 0).sum()),
        "accepted_harmful_states": int((accepted > 0).sum()),
        "accepted_unchanged_states": int((accepted == 0).sum()),
        "baseline_local_iters": int(baseline_total),
        "gated_local_iters": int(gated_total),
        "delta_iters": int(gated_total - baseline_total),
        "relative_percent": float(
            100.0 * (gated_total - baseline_total) / baseline_total
        ),
        "improved_states": int((all_delta < 0).sum()),
        "worsened_states": int((all_delta > 0).sum()),
        "unchanged_states": int((all_delta == 0).sum()),
        "by_trajectory": rows,
        "by_family": by_family,
        "offline_online_cosine_agreement": {
            "rule": "cosine <= 0.99",
            "note": (
                "offline cosine uses recorded ODB log-strain increments; online "
                "cosine uses live DSTRAN tensors accumulated in Fortran"
            ),
            **concordance,
        },
    }
    (OUT / "or008_gated_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
