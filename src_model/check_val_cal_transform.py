from pathlib import Path
import hashlib,json,sys
import h5py,numpy as np
root=Path(r"D:\lunwen");sys.path.insert(0,str(root/"src_model"));from feature_normalizer import TrainOnlyStandardizer
npath=root/"data_processed"/"formal_v1"/"train_only_normalizer_v1.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
before=sha(npath);s=TrainOnlyStandardizer().load(npath);out={"normalizer_sha256_before":before,"fits_on_validation_or_calibration":False,"splits":{}}
for split in ["validation","calibration"]:
 p=root/"data_raw"/"formal_v1"/split/(split+"_dataset_v1.h5"); blocks=[]
 with h5py.File(p,"r") as h:
  for pid in h["trajectories"]:
   g=h["trajectories"][pid];blocks.append(np.concatenate([g["stress_ip"][1:].reshape(-1,6),g["log_strain_ip"][1:].reshape(-1,6),g["sdv_ip"][1:].reshape(-1,12)],axis=1))
 x=np.concatenate(blocks).astype(np.float64);z=s.transform(x);out["splits"][split]={"point_state_rows":len(x),"finite_after_transform":bool(np.isfinite(z).all()),"standardized_mean_per_feature":z.mean(axis=0).tolist(),"standardized_std_per_feature":z.std(axis=0).tolist(),"hdf5_sha256":sha(p)}
after=sha(npath);out["normalizer_sha256_after"]=after;out["hash_unchanged"]=before==after;out["normalizer_file_modified"]=before!=after
(root/"results/week6/normalizer_transform_check.json").write_text(json.dumps(out,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in out.items() if k!="splits"},indent=2));print({k:{kk:vv for kk,vv in v.items() if kk not in ("standardized_mean_per_feature","standardized_std_per_feature")} for k,v in out["splits"].items()})
