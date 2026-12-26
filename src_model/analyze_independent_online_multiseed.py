"""Summarize the five-seed symmetric and asymmetric online controls.

The 24 trajectories and four orientations are frozen in
``configs/independent_online_v3_calibration.json``.  For every seed the
comparison is made against the same untouched record baseline.  The symmetric
seed 20261224 run is the original single-model experiment; the remaining nine
runs live in ``results/independent_online_v3_models``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results" / "independent_online_v3"
MODELS = ROOT / "results" / "independent_online_v3_models"
SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "sample_sd": float(a.std(ddof=1)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def summarize_seed(arm, seed, cfg, baseline):
    rows = []
    if arm == "cubic" and seed == 20261224:
        folder = BASELINE
        source = "results/independent_online_v3/hybrid_*.csv"
    else:
        folder = MODELS / f"{arm}_seed{seed}"
        source = f"results/independent_online_v3_models/{arm}_seed{seed}/hybrid_*.csv"
        progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
        result_path = folder / "results_hybrid.json"
        if result_path.exists():
            runs = json.loads(result_path.read_text(encoding="utf-8"))
            if len(runs) != 24 or not all(run["ok"] for run in runs):
                raise RuntimeError(f"{arm} seed {seed}: incomplete or failed runs")
        elif progress.get("ok") != 24 or progress.get("failed") != 0:
            raise RuntimeError(f"{arm} seed {seed}: progress is not 24/24 successful")

    for record in cfg["trajectories"]:
        pid = record["trajectory_id"]
        base = baseline[pid]
        path = folder / f"hybrid_{pid}.csv"
        hyb = pd.read_csv(path).sort_values(["kinc", "npt"])
        keys_ok = np.array_equal(
            hyb[["kinc", "npt"]].to_numpy(), base[["kinc", "npt"]].to_numpy()
        )
        if not keys_ok or len(hyb) != len(base):
            raise RuntimeError(f"{arm} seed {seed} {pid}: state keys differ from record")
        delta = hyb.local_iters.to_numpy(int) - base.local_iters.to_numpy(int)
        rows.append(
            {
                "trajectory": pid,
                "family": record["family"],
                "orientation": record["orientation_id"],
                "states": int(len(delta)),
                "baseline_local_iters": int(base.local_iters.sum()),
                "hybrid_local_iters": int(hyb.local_iters.sum()),
                "delta_iters": int(delta.sum()),
                "relative_percent": float(
                    100.0 * delta.sum() / base.local_iters.sum()
                ),
                "improved_states": int((delta < 0).sum()),
                "worsened_states": int((delta > 0).sum()),
                "unchanged_states": int((delta == 0).sum()),
            }
        )

    deltas = [row["delta_iters"] for row in rows]
    base_total = sum(row["baseline_local_iters"] for row in rows)
    hyb_total = sum(row["hybrid_local_iters"] for row in rows)
    net = hyb_total - base_total
    return {
        "arm": arm,
        "seed": seed,
        "source": source,
        "trajectories": len(rows),
        "states": int(sum(row["states"] for row in rows)),
        "baseline_local_iters": int(base_total),
        "hybrid_local_iters": int(hyb_total),
        "delta_iters": int(net),
        "relative_percent": float(100.0 * net / base_total),
        "improved_trajectories": int(sum(x < 0 for x in deltas)),
        "worsened_trajectories": int(sum(x > 0 for x in deltas)),
        "equal_trajectories": int(sum(x == 0 for x in deltas)),
        "best_delta_iters": int(min(deltas)),
        "worst_delta_iters": int(max(deltas)),
        "delta_by_trajectory": deltas,
        "rows": rows,
    }


def aggregate(seeds):
    return {
        "seeds": len(seeds),
        "all_seeds_worsen_total": bool(all(s["delta_iters"] > 0 for s in seeds)),
        "delta_iters": mean_sd([s["delta_iters"] for s in seeds]),
        "relative_percent": mean_sd([s["relative_percent"] for s in seeds]),
        "trajectories_improved": mean_sd(
            [s["improved_trajectories"] for s in seeds]
        ),
        "trajectories_worsened": mean_sd(
            [s["worsened_trajectories"] for s in seeds]
        ),
        "states_improved": mean_sd(
            [sum(r["improved_states"] for r in s["rows"]) for s in seeds]
        ),
        "states_worsened": mean_sd(
            [sum(r["worsened_states"] for r in s["rows"]) for s in seeds]
        ),
    }


def main():
    cfg = json.loads(
        (ROOT / "configs" / "independent_online_v3_calibration.json").read_text(
            encoding="utf-8"
        )
    )
    baseline = {}
    for record in cfg["trajectories"]:
        pid = record["trajectory_id"]
        frame = pd.read_csv(BASELINE / f"record_{pid}.csv").sort_values(
            ["kinc", "npt"]
        )
        baseline[pid] = frame

    arms = {}
    for arm in ("cubic", "nonsym"):
        seeds = [summarize_seed(arm, seed, cfg, baseline) for seed in SEEDS]
        arms[arm] = {"seeds": seeds, "aggregate": aggregate(seeds)}

    paired = []
    for sym, nonsym in zip(arms["cubic"]["seeds"], arms["nonsym"]["seeds"]):
        assert sym["seed"] == nonsym["seed"]
        diff = sym["delta_iters"] - nonsym["delta_iters"]
        paired.append(
            {
                "seed": sym["seed"],
                "cubic_delta_iters": sym["delta_iters"],
                "nonsym_delta_iters": nonsym["delta_iters"],
                "cubic_minus_nonsym_delta_iters": int(diff),
                "cubic_minus_nonsym_relative_percent": float(
                    100.0 * diff / sym["baseline_local_iters"]
                ),
            }
        )

    result = {
        "scope": (
            "24 frozen calibration-split trajectories (4 orientations x 6 families), "
            "unconditional v3 online hybrid versus identical record baseline"
        ),
        "sign_convention": (
            "delta_iters = hybrid - baseline; negative means fewer local Newton iterations"
        ),
        "arms": arms,
        "paired_cubic_minus_nonsym": {
            "seed_pairs": paired,
            "delta_iters": mean_sd(
                [row["cubic_minus_nonsym_delta_iters"] for row in paired]
            ),
            "relative_percent": mean_sd(
                [row["cubic_minus_nonsym_relative_percent"] for row in paired]
            ),
            "cubic_better_or_equal_seeds": int(
                sum(
                    row["cubic_minus_nonsym_delta_iters"] <= 0
                    for row in paired
                )
            ),
        },
    }

    for arm, filename in (
        ("cubic", "cubic_multiseed_online_summary.json"),
        ("nonsym", "nonsym_multiseed_online_summary.json"),
    ):
        payload = {
            "scope": result["scope"],
            "sign_convention": result["sign_convention"],
            **arms[arm],
        }
        (MODELS / filename).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    (MODELS / "multiseed_online_paired_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    for arm in ("cubic", "nonsym"):
        print(
            arm,
            json.dumps(
                {
                    "per_seed": [
                        {
                            "seed": s["seed"],
                            "delta_iters": s["delta_iters"],
                            "relative_percent": round(s["relative_percent"], 4),
                            "improved": s["improved_trajectories"],
                            "worsened": s["worsened_trajectories"],
                        }
                        for s in arms[arm]["seeds"]
                    ],
                    "aggregate": arms[arm]["aggregate"],
                },
                indent=2,
            ),
        )
    print("paired", json.dumps(result["paired_cubic_minus_nonsym"], indent=2))


if __name__ == "__main__":
    main()
