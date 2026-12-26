"""Analyze corrected single-GRU online runs on six validation trajectories.

All hybrid runs retain the exact Newton correction and differ from the
baseline only in the initial stress.  Baseline local-iteration logs are the
archived record-mode runs; FV1_0641 uses the newly generated corrected record
run.  This is a validation/mechanism study, not the sealed final test.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corrected_symmetry_v2"
IDS = ["FV1_0641", "FV1_0671", "FV1_0695", "FV1_0727", "FV1_0759", "FV1_0783"]


def main():
    manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
    meta = {r["trajectory_id"]: r for r in manifest}
    rows = []
    labels = []
    with h5py.File(ROOT / "data_raw" / "formal_v1" / "validation" / "validation_dataset_v1.h5", "r") as h:
        for pid in IDS:
            hp = OUT / f"online_single_seed20261224_{pid}_hybrid.csv"
            if pid == "FV1_0641":
                rp = OUT / "online_single_seed20261224_FV1_0641_record.csv"
            else:
                rp = ROOT / "results" / "online_crosspath" / f"record_{pid}.csv"
            hybrid = pd.read_csv(hp)
            record = pd.read_csv(rp)
            keys = ["kinc", "kstep", "noel", "npt"]
            assert len(hybrid) == len(record)
            assert np.array_equal(hybrid[keys].to_numpy(), record[keys].to_numpy())
            truth = h["trajectories"][pid]["stress_ip"][:]
            pred = np.zeros((len(hybrid), 6))
            current = np.zeros_like(pred)
            persistence = np.zeros_like(pred)
            delta = hybrid[[f"delta{i}" for i in range(1, 7)]].to_numpy()
            for j, row in hybrid.iterrows():
                k, ip = int(row.kinc), int(row.npt) - 1
                assert 1 <= k < len(truth)
                prev = truth[k - 1, ip]
                current[j] = truth[k, ip]
                persistence[j] = prev
                pred[j] = prev + delta[j]
            err = pred - current
            pe = persistence - current
            di = hybrid.local_iters.to_numpy(dtype=int) - record.local_iters.to_numpy(dtype=int)
            rows.append(
                {
                    "trajectory": pid, "family": meta[pid]["family"], "states": len(hybrid),
                    "used": int((hybrid.used == 1).sum()),
                    "record_local_iters": int(record.local_iters.sum()),
                    "hybrid_local_iters": int(hybrid.local_iters.sum()),
                    "delta_local_iters": int(di.sum()),
                    "relative_percent": float(100 * di.sum() / record.local_iters.sum()),
                    "improved_states": int((di < 0).sum()),
                    "worsened_states": int((di > 0).sum()),
                    "unchanged_states": int((di == 0).sum()),
                    "oracle_max_saving": int(-di[di < 0].sum()),
                    "online_increment_RMSE_MPa": float(np.sqrt(np.mean(err * err))),
                    "online_increment_MAE_MPa": float(np.mean(np.abs(err))),
                    "online_increment_P95_MPa": float(np.percentile(np.abs(err), 95)),
                    "online_increment_max_MPa": float(np.abs(err).max()),
                    "persistence_RMSE_MPa": float(np.sqrt(np.mean(pe * pe))),
                    "fraction_states_prediction_closer_than_persistence": float(
                        np.mean(np.max(np.abs(err[1:]), axis=1) < np.max(np.abs(pe[1:]), axis=1))
                    ),
                }
            )
            for j in range(len(hybrid)):
                labels.append(
                    {
                        "trajectory": pid, "family": meta[pid]["family"], "kinc": int(hybrid.iloc[j].kinc),
                        "kstep": int(hybrid.iloc[j].kstep), "noel": int(hybrid.iloc[j].noel),
                        "npt": int(hybrid.iloc[j].npt), "delta_iters": int(di[j]),
                        **{f"delta{i}": float(delta[j, i - 1]) for i in range(1, 7)},
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "corrected_single_online_by_trajectory.csv", index=False)
    total = {
        "trajectories": len(df), "states": int(df.states.sum()),
        "record_local_iters": int(df.record_local_iters.sum()),
        "hybrid_local_iters": int(df.hybrid_local_iters.sum()),
        "delta_local_iters": int(df.delta_local_iters.sum()),
        "relative_percent": float(100 * df.delta_local_iters.sum() / df.record_local_iters.sum()),
        "improved_states": int(df.improved_states.sum()),
        "worsened_states": int(df.worsened_states.sum()),
        "unchanged_states": int(df.unchanged_states.sum()),
        "oracle_max_saving": int(df.oracle_max_saving.sum()),
        "scope": "six validation trajectories, one shared orientation OR008, alpha=1, no gate (one model has zero ensemble std)",
    }
    (OUT / "corrected_single_online_summary.json").write_text(
        json.dumps({"total": total, "by_trajectory": rows}, indent=2), encoding="utf-8"
    )
    pd.DataFrame(labels).to_csv(OUT / "corrected_single_online_labels.csv", index=False)
    print(json.dumps({"total": total, "by_trajectory": rows}, indent=2))


if __name__ == "__main__":
    main()
