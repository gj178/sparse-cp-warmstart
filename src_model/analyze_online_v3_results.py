"""Analyze the six online-consistent v3 Abaqus hybrid validation runs."""
from __future__ import annotations

import json
import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "online_consistent_v3"
IDS = ["FV1_0641", "FV1_0671", "FV1_0695", "FV1_0727", "FV1_0759", "FV1_0783"]
manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
meta = {r["trajectory_id"]: r for r in manifest}
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="v3"); ap.add_argument("--jobprefix", default="v3"); args = ap.parse_args()
tag = args.tag; jobprefix = args.jobprefix
rows = []; labels = []
for pid in IDS:
    a = pd.read_csv(OUT / f"online_{tag}_{pid}_hybrid.csv").sort_values(["kinc", "npt"])
    if pid == "FV1_0641":
        b = pd.read_csv(ROOT / "results" / "corrected_symmetry_v2" / "online_single_seed20261224_FV1_0641_record.csv").sort_values(["kinc", "npt"])
    else:
        b = pd.read_csv(ROOT / "results" / "online_crosspath" / f"record_{pid}.csv").sort_values(["kinc", "npt"])
    assert np.array_equal(a[["kinc", "npt"]].to_numpy(), b[["kinc", "npt"]].to_numpy())
    pred_delta = a[[f"delta{i}" for i in range(1, 7)]].to_numpy()
    d = a.local_iters.to_numpy(int) - b.local_iters.to_numpy(int)
    z = np.load(ROOT / "data_raw" / "formal_v1" / "validation" / "npz" / f"{pid}.npz")
    k = a.kinc.to_numpy(int); ip = a.npt.to_numpy(int) - 1
    truth_delta = z["stress_ip"][k, ip] - z["stress_ip"][k - 1, ip]
    err = pred_delta - truth_delta; persist = -truth_delta
    ae = np.abs(err); pe = np.abs(persist)
    rows.append({
        "trajectory": pid, "family": meta[pid]["family"], "states": len(a),
        "record_local_iters": int(b.local_iters.sum()), "v3_local_iters": int(a.local_iters.sum()),
        "delta_iters": int(d.sum()), "relative_percent": float(100 * d.sum() / b.local_iters.sum()),
        "improved_states": int((d < 0).sum()), "worsened_states": int((d > 0).sum()), "unchanged_states": int((d == 0).sum()),
        "oracle_max_saving": int(-d[d < 0].sum()),
        "online_increment_RMSE_MPa": float(np.sqrt(np.mean(err * err))),
        "online_increment_MAE_MPa": float(np.mean(ae)),
        "online_increment_P95_MPa": float(np.percentile(ae, 95)),
        "online_increment_max_MPa": float(ae.max()),
        "persistence_RMSE_MPa": float(np.sqrt(np.mean(persist * persist))),
        "fraction_states_prediction_closer_maxcomp": float(np.mean(np.max(ae[1:], axis=1) < np.max(pe[1:], axis=1))),
    })
    for j in range(len(a)):
        labels.append({"trajectory": pid, "family": meta[pid]["family"], "kinc": int(k[j]), "npt": int(ip[j] + 1),
                       "delta_iters": int(d[j]), **{f"delta{i}": float(pred_delta[j, i - 1]) for i in range(1, 7)}})
df = pd.DataFrame(rows); df.to_csv(OUT / f"{tag}_online_by_trajectory.csv", index=False)
pd.DataFrame(labels).to_csv(OUT / f"{tag}_online_labels.csv", index=False)
total = {"trajectories": 6, "states": int(df.states.sum()), "record_local_iters": int(df.record_local_iters.sum()),
         "v3_local_iters": int(df.v3_local_iters.sum()), "delta_iters": int(df.delta_iters.sum()),
         "relative_percent": float(100 * df.delta_iters.sum() / df.record_local_iters.sum()),
         "improved_states": int(df.improved_states.sum()), "worsened_states": int(df.worsened_states.sum()),
         "unchanged_states": int(df.unchanged_states.sum()), "oracle_max_saving": int(df.oracle_max_saving.sum())}
# Abaqus success/message summary.
jobs = {}
for pid in IDS:
    stem = "v3_hybrid_0641" if jobprefix == "v3" and pid == "FV1_0641" else f"{jobprefix}_{pid}"
    msg = (ROOT / "experiments" / "online_consistent_v3" / "online_model" / f"{stem}.msg").read_text(errors="ignore")
    jobs[pid] = {"job": stem, "errors": int(re.search(r"(\d+)\s+ERROR MESSAGES", msg).group(1)),
                 "cutbacks": int(re.search(r"(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION", msg).group(1))}
(OUT / f"{tag}_online_summary.json").write_text(json.dumps({"total": total, "by_trajectory": rows, "jobs": jobs}, indent=2), encoding="utf-8")
print(json.dumps({"total": total, "by_trajectory": rows, "jobs": jobs}, indent=2))
