from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import h5py
import numpy as np
ROOT=Path(r"D:\lunwen")
sys.path.insert(0,str(ROOT/"src_model"))
from feature_normalizer import TrainOnlyStandardizer
h5p=ROOT/"data_raw"/"formal_v1"/"train"/"training_dataset_v1.h5"
out=ROOT/"data_processed"/"formal_v1"; out.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
blocks={"stress":[],"log_strain":[],"sdv":[]}; nstates=0
with h5py.File(h5p,"r") as h:
 groups=h["trajectories"]
 for pid in groups:
  g=groups[pid]; nstates+=len(g["time"])-1
  blocks["stress"].append(g["stress_ip"][1:].reshape(-1,6))
  blocks["log_strain"].append(g["log_strain_ip"][1:].reshape(-1,6))
  blocks["sdv"].append(g["sdv_ip"][1:].reshape(-1,12))
stress=np.concatenate(blocks["stress"],axis=0); strain=np.concatenate(blocks["log_strain"],axis=0); sdv=np.concatenate(blocks["sdv"],axis=0)
x=np.concatenate([stress,strain,sdv],axis=1).astype(np.float64)
names=[f"S{i}" for i in range(1,7)]+[f"LE{i}" for i in range(1,7)]+[f"SDV{i}" for i in range(1,13)]
s=TrainOnlyStandardizer().fit(x,"train",names,scale_floor=1e-8)
outp=out/"train_only_normalizer_v1.json"; s.save(outp)
loaded=TrainOnlyStandardizer().load(outp)
check=loaded.transform(x[:100]); report={"normalizer":str(outp),"fitted_split":"train","training_trajectories":640,"accepted_states":nstates,"integration_points":8,"point_state_rows":len(x),"features":names,"mean":s.mean.tolist(),"population_std":s.scale.tolist(),"feature_min":x.min(axis=0).tolist(),"feature_max":x.max(axis=0).tolist(),"train_hdf5_sha256":sha(h5p),"normalizer_sha256":sha(outp),"self_check_finite":bool(np.isfinite(check).all()),"validation_or_test_rows_used_for_fitting":0}
(out/"train_only_normalizer_v1_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k not in ("mean","population_std","feature_min","feature_max","features")},indent=2))
print("stress_mean",s.mean[:6]); print("stress_std",s.scale[:6]); print("sdv_std",s.scale[12:])
