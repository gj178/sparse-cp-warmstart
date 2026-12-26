"""Cheap-feature gain gate trained with real v3 counterfactual iteration labels.

Development labels: 24 frozen calibration trajectories x 6 families x 4
orientations, 31,200 states.  Evaluation is leave-one-orientation-out, so
every reported accepted state belongs to an orientation absent from fitting.
The target is delta = hybrid - baseline local iterations (negative is useful).
"""
from __future__ import annotations
import json
import joblib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results"/"gain_gate_v3"; OUT.mkdir(parents=True,exist_ok=True)
cfg=json.loads((ROOT/"configs"/"independent_online_v3_calibration.json").read_text()); rows=[]
for c in cfg["trajectories"]:
 pid=c["trajectory_id"]; z=np.load(ROOT/"data_raw"/"formal_v1"/"calibration"/"npz"/f"{pid}.npz"); rec=pd.read_csv(ROOT/"results"/"independent_online_v3"/f"record_{pid}.csv").sort_values(["kinc","npt"]); hyb=pd.read_csv(ROOT/"results"/"independent_online_v3"/f"hybrid_{pid}.csv").sort_values(["kinc","npt"]); d=(hyb.local_iters-rec.local_iters).to_numpy(int)
 le=z["log_strain_ip"]; sdv=z["sdv_ip"]; stress=z["stress_ip"];T=len(le)-1
 # Per-IP previous strain increment and direction cosine.
 previnc=np.zeros((T,8,6)); cos=np.ones((T,8)); incnorm=np.zeros((T,8));
 for ip in range(8):
  inc=le[1:,ip]-le[:-1,ip]; incnorm[:,ip]=np.linalg.norm(inc,axis=1)
  if T>1:
   cos[1:,ip]=np.sum(inc[1:]*inc[:-1],axis=1)/(incnorm[1:,ip]*incnorm[:-1,ip]+1e-30)
 k=rec.kinc.to_numpy(int); ipi=rec.npt.to_numpy(int)-1; ds=np.maximum(np.abs(stress[k,ipi]-stress[k-1,ipi]),0); act=sdv[k,ipi]-sdv[k-1,ipi]
 previnc=le[k,ipi]-le[k-1,ipi]
 rows.append(pd.DataFrame({"trajectory":pid,"family":c["family"],"orientation":c["orientation_id"],"kinc":k,"npt":ipi+1,"delta":d,
  "cos":cos[k-1,ipi],"inc_norm":incnorm[k-1,ipi],"inc_max":np.max(np.abs(previnc),axis=1),"progress":k/T,
  "mises_prev":z["mises_ip"][k-1,ipi],"sdv_abs_norm":np.linalg.norm(np.abs(sdv[k-1,ipi])),"sdv_activity_norm":np.linalg.norm(act),"sdv_activity_max":np.max(np.abs(act),axis=1)}))
df=pd.concat(rows,ignore_index=True); feats=["cos","inc_norm","inc_max","progress","mises_prev","sdv_abs_norm","sdv_activity_norm","sdv_activity_max"]
X=df[feats].to_numpy(float); y=df.delta.to_numpy(float); ori=df.orientation.to_numpy(); out={}; pred=np.zeros(len(df)); thresholds=[-0.5,-0.25,0,0.25,0.5]
for hold in sorted(set(ori)):
 tr=ori!=hold;te=~tr
 # Extremely randomized trees handle heterogeneous path regimes; capped depth regularizes.
 model=HistGradientBoostingRegressor(max_iter=250,max_depth=5,learning_rate=.04,min_samples_leaf=40,l2_regularization=1.0,random_state=20261226)
 model.fit(X[tr],y[tr]);pred[te]=model.predict(X[te])
df["pred_delta"]=pred;df.to_csv(OUT/"gate_counterfactual_predictions.csv",index=False)
final_model=HistGradientBoostingRegressor(max_iter=250,max_depth=5,learning_rate=.04,min_samples_leaf=40,l2_regularization=1.0,random_state=20261226)
final_model.fit(X,y);joblib.dump(final_model,OUT/"cheap_gain_gate_v3.joblib")
for th in thresholds:
 acc=pred<=th; saved=-df.delta.to_numpy()[acc]; res={"threshold_pred_delta":th,"accepted":int(acc.sum()),"coverage_percent":float(100*acc.mean()),"net_delta_iters":int(df.delta.to_numpy()[acc].sum()),"net_saved_iters":int(saved.sum()),"beneficial_states":int((df.delta.to_numpy()[acc]<0).sum()),"harmful_states":int((df.delta.to_numpy()[acc]>0).sum()),"by_orientation":{}}
 for h in sorted(set(ori)):
  m=acc&(ori==h);res["by_orientation"][h]={"accepted":int(m.sum()),"net_delta_iters":int(df.delta.to_numpy()[m].sum())}
 out[str(th)]=res
(OUT/"leave_one_orientation_out.json").write_text(json.dumps({"features":feats,"states":len(df),"counterfactual_all_states_delta":int(df.delta.sum()),"results":out},indent=2),encoding="utf-8")
print(json.dumps(out,indent=2))
