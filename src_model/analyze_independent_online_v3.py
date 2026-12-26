"""Analyze 24 pre-registered calibration-split online trajectories for v3."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "independent_online_v3"
cfg = json.loads((ROOT / "configs" / "independent_online_v3_calibration.json").read_text())
rows = []
for c in cfg["trajectories"]:
    pid, fam, ori = c["trajectory_id"], c["family"], c["orientation_id"]
    rec = pd.read_csv(OUT / f"record_{pid}.csv").sort_values(["kinc", "npt"])
    hyb = pd.read_csv(OUT / f"hybrid_{pid}.csv").sort_values(["kinc", "npt"])
    assert np.array_equal(rec[["kinc", "npt"]].to_numpy(), hyb[["kinc", "npt"]].to_numpy())
    d = hyb.local_iters.to_numpy(int) - rec.local_iters.to_numpy(int)
    z = np.load(ROOT / "data_raw" / "formal_v1" / "calibration" / "npz" / f"{pid}.npz")
    k = hyb.kinc.to_numpy(int); ip = hyb.npt.to_numpy(int) - 1
    pred = hyb[[f"delta{i}" for i in range(1, 7)]].to_numpy()
    truth_delta = z["stress_ip"][k, ip] - z["stress_ip"][k - 1, ip]
    err = pred - truth_delta; persist = -truth_delta
    rows.append({"trajectory": pid, "family": fam, "orientation": ori, "states": len(d),
                 "baseline_local_iters": int(rec.local_iters.sum()), "hybrid_local_iters": int(hyb.local_iters.sum()),
                 "delta_iters": int(d.sum()), "relative_percent": float(100*d.sum()/rec.local_iters.sum()),
                 "improved_states": int((d<0).sum()), "worsened_states": int((d>0).sum()), "unchanged_states": int((d==0).sum()),
                 "oracle_max_saving": int(-d[d<0].sum()),
                 "online_increment_RMSE_MPa": float(np.sqrt(np.mean(err*err))), "online_increment_MAE_MPa": float(np.mean(np.abs(err))),
                 "persistence_RMSE_MPa": float(np.sqrt(np.mean(persist*persist))),
                 "fraction_states_prediction_closer_maxcomp": float(np.mean(np.max(np.abs(err[1:]),axis=1)<np.max(np.abs(persist[1:]),axis=1)))})
df = pd.DataFrame(rows); df.to_csv(OUT / "independent_by_trajectory.csv", index=False)
byfam = df.groupby("family").agg(trajectories=("trajectory","size"), baseline_local_iters=("baseline_local_iters","sum"), hybrid_local_iters=("hybrid_local_iters","sum"),
                                 delta_iters=("delta_iters","sum"), mean_relative_percent=("relative_percent","mean"), worst_delta_iters=("delta_iters","max"),
                                 predicted_RMSE_mean=("online_increment_RMSE_MPa","mean"), persistence_RMSE_mean=("persistence_RMSE_MPa","mean")).reset_index()
byfam.to_csv(OUT / "independent_by_family.csv", index=False)
rng = np.random.default_rng(20261226); gains=[]
for _ in range(5000):
    sel = rng.integers(0,len(df),len(df)); gains.append(df.delta_iters.to_numpy()[sel].sum())
total = {"trajectories":len(df),"states":int(df.states.sum()),"baseline_local_iters":int(df.baseline_local_iters.sum()),"hybrid_local_iters":int(df.hybrid_local_iters.sum()),
         "delta_iters":int(df.delta_iters.sum()),"relative_percent":float(100*df.delta_iters.sum()/df.baseline_local_iters.sum()),
         "trajectory_bootstrap_delta_95ci":np.quantile(gains,[.025,.975]).tolist(),"trajectories_improved":int((df.delta_iters<0).sum()),
         "trajectories_worsened":int((df.delta_iters>0).sum()),"best_delta_iters":int(df.delta_iters.min()),"worst_delta_iters":int(df.delta_iters.max())}
result={"scope":"24 calibration-split trajectories, 4 orientations x 6 families, frozen before first run; unconditional single v3 e300","total":total,"by_family":byfam.to_dict(orient="records"),"rows":rows}
(OUT / "independent_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps({"total":total,"by_family":byfam.to_dict(orient="records")},indent=2))
