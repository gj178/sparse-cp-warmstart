"""Evaluate calibration-trained cheap gate on untouched-for-gate OR008 six paths."""
from __future__ import annotations
import json
from pathlib import Path
import joblib,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results"/"gain_gate_v3"; lab=pd.read_csv(ROOT/"results"/"online_consistent_v3"/"v3e300_online_labels.csv"); model=joblib.load(OUT/"cheap_gain_gate_v3.joblib"); rows=[]
for pid,g in lab.groupby("trajectory"):
 g=g.sort_values(["kinc","npt"]);z=np.load(ROOT/"data_raw"/"formal_v1"/"validation"/"npz"/f"{pid}.npz");le=z["log_strain_ip"];sdv=z["sdv_ip"];stress=z["stress_ip"];T=len(le)-1;cos=np.ones((T,8));incnorm=np.zeros((T,8))
 for ip in range(8):
  inc=le[1:,ip]-le[:-1,ip];incnorm[:,ip]=np.linalg.norm(inc,axis=1)
  if T>1:cos[1:,ip]=np.sum(inc[1:]*inc[:-1],axis=1)/(incnorm[1:,ip]*incnorm[:-1,ip]+1e-30)
 k=g.kinc.to_numpy(int);ipi=g.npt.to_numpy(int)-1;previnc=le[k,ipi]-le[k-1,ipi];act=sdv[k,ipi]-sdv[k-1,ipi]
 rows.append(pd.DataFrame({"trajectory":pid,"family":g.family.iloc[0],"kinc":k,"npt":ipi+1,"delta":g.delta_iters.to_numpy(int),"cos":cos[k-1,ipi],"inc_norm":incnorm[k-1,ipi],"inc_max":np.max(np.abs(previnc),axis=1),"progress":k/T,"mises_prev":z["mises_ip"][k-1,ipi],"sdv_abs_norm":np.linalg.norm(np.abs(sdv[k-1,ipi])),"sdv_activity_norm":np.linalg.norm(act),"sdv_activity_max":np.max(np.abs(act),axis=1)}))
df=pd.concat(rows,ignore_index=True);feats=["cos","inc_norm","inc_max","progress","mises_prev","sdv_abs_norm","sdv_activity_norm","sdv_activity_max"];df["pred_delta"]=model.predict(df[feats].to_numpy(float));df.to_csv(OUT/"or008_external_predictions.csv",index=False)
res={"scope":"OR008 six trajectories; gate model fit on OR005/020/039/040 calibration cohort only","thresholds":{}}
for th in [-0.5,-0.25,0.0]:
 m=df.pred_delta.to_numpy()<=th;d=df.delta.to_numpy();b={"accepted":int(m.sum()),"coverage_percent":float(100*m.mean()),"net_delta_iters":int(d[m].sum()),"beneficial":int((d[m]<0).sum()),"harmful":int((d[m]>0).sum()),"by_family":{}}
 for fam,g in df[m].groupby("family"):b["by_family"][fam]={"accepted":len(g),"net_delta_iters":int(g.delta.sum())}
 res["thresholds"][str(th)]=b
(OUT/"or008_external.json").write_text(json.dumps(res,indent=2),encoding="utf-8");print(json.dumps(res,indent=2))
