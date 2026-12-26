from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import h5py,numpy as np,pandas as pd,torch
import torch.nn as nn
from scipy.stats import spearmanr

ROOT=Path(r"D:\lunwen");OUT=ROOT/"results"/"ensemble_v2";OUT.mkdir(parents=True,exist_ok=True)
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"];mp={x["trajectory_id"]:x for x in manifest}
norm=json.loads((ROOT/"results"/"adjustment_v2_corrected"/"train_only_residual_normalizer.json").read_text())
m_ps=np.array(norm["prev_stress_mean"]);s_ps=np.array(norm["prev_stress_scale"]);m_le=np.array(norm["current_LE_mean"]);s_le=np.array(norm["current_LE_scale"]);m_dle=np.array(norm["delta_LE_mean"]);s_dle=np.array(norm["delta_LE_scale"]);m_sd=np.array(norm["prev_SDV_mean"]);s_sd=np.array(norm["prev_SDV_scale"]);m_ds=np.array(norm["delta_stress_mean"]);s_ds=np.array(norm["delta_stress_scale"])
def Rmat(e):
 p,P,q=np.radians(e);c1,c2,s1,s2,cp,sp=np.cos(p),np.cos(q),np.sin(p),np.sin(q),np.cos(P),np.sin(P);return np.array([[c1*c2-s1*s2*cp,s1*c2+c1*s2*cp,s2*sp],[-c1*s2-s1*c2*cp,-s1*s2+c1*c2*cp,c2*sp],[s1*sp,-c1*sp,cp]],float)
def vec_to_mat(v):
 out=np.empty(v.shape[:-1]+(3,3),float);out[...,0,0]=v[...,0];out[...,1,1]=v[...,1];out[...,2,2]=v[...,2];out[...,0,1]=out[...,1,0]=v[...,3];out[...,0,2]=out[...,2,0]=v[...,4];out[...,1,2]=out[...,2,1]=v[...,5];return out
def mat_to_vec(m):return np.stack([m[...,0,0],m[...,1,1],m[...,2,2],m[...,0,1],m[...,0,2],m[...,1,2]],axis=-1)
def stress_to_crystal(v,R):return mat_to_vec(np.matmul(np.matmul(R.T,vec_to_mat(v)),R))
def stress_to_sample(v,R):return mat_to_vec(np.matmul(np.matmul(R,vec_to_mat(v)),R.T))
def strain_to_crystal(v,R):
 m=vec_to_mat(v);m[...,0,1]=m[...,1,0]=v[...,3]/2;m[...,0,2]=m[...,2,0]=v[...,4]/2;m[...,1,2]=m[...,2,1]=v[...,5]/2;c=np.matmul(np.matmul(R.T,m),R);return np.stack([c[...,0,0],c[...,1,1],c[...,2,2],2*c[...,0,1],2*c[...,0,2],2*c[...,1,2]],axis=-1)
def mises(a):
 a11,a22,a33,a12,a13,a23=a.T;return np.sqrt(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2))
class GRU(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(30,64,batch_first=True);self.head=nn.Linear(64,6)
 def forward(self,x):return self.head(self.gru(x)[0])
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
paths={20261224:ROOT/"models"/"adjustment_v2_corrected"/"gru64_residual.pt"};paths.update({s:ROOT/"models"/"ensemble_v2"/f"seed_{s}"/"gru64_residual.pt" for s in range(20261225,20261229)})

def load_split(split):
 fname="training_dataset_v1.h5" if split=="train" else split+"_dataset_v1.h5"
 xs=[];ids=[];lens=[];Rs=[];prevG=[];trueG=[]
 with h5py.File(ROOT/"data_raw"/"formal_v1"/split/fname,"r") as h:
  for pid in h["trajectories"]:
   c=mp[pid];R=Rmat(c["euler_deg"]);g=h["trajectories"][pid];S=g["stress_ip"][:].astype(float);LE=g["log_strain_ip"][:].astype(float);SDV=g["sdv_ip"][:].astype(float);F=len(S)
   sc=stress_to_crystal(S,R);lec=strain_to_crystal(LE,R);prevS=np.zeros_like(sc);prevS[1:]=sc[:-1];prevSDV=np.zeros_like(SDV);prevSDV[1:]=SDV[:-1];dlec=np.zeros_like(lec);dlec[1:]=lec[1:]-lec[:-1];target=np.zeros_like(sc);target[1:]=sc[1:]-sc[:-1]
   x=np.concatenate([(prevS-m_ps)/s_ps,(lec-m_le)/s_le,(dlec-m_dle)/s_dle,(prevSDV-m_sd)/s_sd],axis=2);y=(target-m_ds)/s_ds
   for ip in range(8):xs.append(x[:,ip,:].astype(np.float32));ids.append(pid);lens.append(F);Rs.append(R);pg=np.zeros((F,6));pg[1:]=S[:-1,ip];prevG.append(pg);trueG.append(S[:,ip])
 return {"x":xs,"ids":ids,"lens":lens,"R":Rs,"prev":prevG,"true":trueG}

def predictions(data,model):
 L=max(data["lens"]);N=len(data["x"]);x=np.zeros((N,L,30),np.float32)
 for i,a in enumerate(data["x"]):x[i,:len(a)]=a
 out=[]
 with torch.no_grad():
  for i in range(0,N,64):out.append(model(torch.from_numpy(x[i:i+64]).to(device)).cpu().numpy())
 dn=np.concatenate(out);delta=dn*s_ds.astype(np.float32)+m_ds.astype(np.float32);pred=[]
 for i in range(N):
  n=data["lens"][i];pg=data["prev"][i];dg=stress_to_sample(delta[i,:n],data["R"][i]);p=pg+dg;p[0]=0;pred.append(p)
 return pred

def stack_predictions(preds):
 M=len(preds);N=len(preds[0]);L=max(len(p) for pred in preds for p in pred);out=np.zeros((M,N,L,6),np.float32)
 for m,pred in enumerate(preds):
  for i,p in enumerate(pred):out[m,i,:len(p)]=p
 return out

models=[]
for seed,path in paths.items():
 m=GRU().to(device);ck=torch.load(path,map_location=device,weights_only=True);m.load_state_dict(ck["state_dict"]);m.eval();models.append(m)

val=load_split("validation");cal=load_split("calibration")
# Validation per-seed predictions are already saved; reconstruct to ensure same path and generic stack.
vp=[];cp=[]
for m in models:
 print("PREDICT_MODEL",flush=True);vp.append(predictions(val,m));cp.append(predictions(cal,m))
V=stack_predictions(vp);C=stack_predictions(cp);np.save(OUT/"validation_ensemble_predictions_global.npy",V);np.save(OUT/"calibration_ensemble_predictions_global.npy",C)

def eval_ensemble(P,data,index=None,threshold=None,q=None):
 idx=range(len(data["x"])) if index is None else index;errs=[];base=[];true=[];uncmax=[];uncrms=[];pm=[];tm=[]
 mean=P.mean(axis=0)
 for i in idx:
  n=data["lens"][i];p=mean[i,1:n];t=data["true"][i][1:n];e=p-t;be=data["prev"][i][1:n]-t;sd=P[:,i,1:n,:].std(axis=0);errs.append(e);base.append(be);true.append(t);uncmax.append(sd.max(axis=1));uncrms.append(np.sqrt(np.mean(sd**2,axis=1)));pm.append(mises(p));tm.append(mises(t))
 e=np.concatenate(errs);be=np.concatenate(base);t=np.concatenate(true);u=np.concatenate(uncmax);ur=np.concatenate(uncrms);pm=np.concatenate(pm);ainf=np.max(np.abs(e),axis=1);binf=np.max(np.abs(be),axis=1);vinf=np.max(np.abs(t));out={"n":len(e),"rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.mean(np.abs(e))),"mises_rmse":float(np.sqrt(np.mean((pm-np.concatenate(tm))**2))),"p95_abs_component":float(np.percentile(np.abs(e),95)),"p99_abs_component":float(np.percentile(np.abs(e),99)),"max_abs_component":float(np.abs(e).max()),"mean_ensemble_max_std":float(u.mean()),"spearman_uncertainty_error":float(spearmanr(u,ainf).statistic),"benefit_over_persistence_fraction":float(np.mean(ainf<binf))}
 if threshold is not None:
  accept=q*u<=threshold;out.update({"threshold_MPa":threshold,"accepted_fraction":float(accept.mean()),"accepted_model_rmse":float(np.sqrt(np.mean(e[accept]**2))) if accept.any() else None,"accepted_p95_abs":float(np.percentile(np.abs(e[accept]),95)) if accept.any() else None,"accepted_violation_rate":float(np.mean(ainf[accept]>threshold)) if accept.any() else None,"accepted_benefit_fraction":float(np.mean(ainf[accept]<binf[accept])) if accept.any() else None})
 return out
vm=eval_ensemble(V,val);print("VALIDATION_ENSEMBLE",json.dumps(vm),flush=True)
# Calibration orientation split: whole orientations, hash-based 10/10.
cal_oris=sorted(set(mp[pid]["orientation_id"] for pid in cal["ids"]));fit_oris={o for o in cal_oris if int(hashlib.sha256((o+"gate-fit-v1").encode()).hexdigest()[:8],16)%2==0}
if len(fit_oris)!=10: fit_oris=set(cal_oris[::2])
fit_idx=[i for i,pid in enumerate(cal["ids"]) if mp[pid]["orientation_id"] in fit_oris];eval_idx=[i for i,pid in enumerate(cal["ids"]) if mp[pid]["orientation_id"] not in fit_oris]
# Fit normalized conformal score on fit half only.
meanC=C.mean(axis=0);scores=[];ufit=[]
for i in fit_idx:
 n=cal["lens"][i];p=meanC[i,1:n];t=cal["true"][i][1:n];u=C[:,i,1:n,:].std(axis=0).max(axis=1);emax=np.max(np.abs(p-t),axis=1);scores.append(emax/(u+1e-6));ufit.append(u)
scores=np.concatenate(scores);alpha=.10;q=float(np.quantile(scores,math.ceil((len(scores)+1)*(1-alpha))/len(scores),method="higher"));q=min(q,float(np.quantile(scores,.995)))
cal_fit=eval_ensemble(C,cal,fit_idx);cal_eval=eval_ensemble(C,cal,eval_idx)
gate_rows=[]
for tau in [2,3,4,5,6,8,10,15]:
 r=eval_ensemble(C,cal,eval_idx,threshold=tau,q=q);gate_rows.append(r)
gate=pd.DataFrame(gate_rows);gate.to_csv(OUT/"gate_risk_coverage_calibration_eval.csv",index=False)
val_gate=[]
for tau in [2,3,4,5,6,8,10,15]:val_gate.append(eval_ensemble(V,val,threshold=tau,q=q))
pd.DataFrame(val_gate).to_csv(OUT/"gate_risk_coverage_validation_secondary.csv",index=False)
report={"ensemble_seeds":list(paths),"validation":vm,"calibration_gate_fit":{"orientations":sorted(fit_oris),"metrics":cal_fit,"conformal_alpha":alpha,"score":"max_abs_component_error/(max_component_ensemble_std+1e-6)","q_conformal":q},"calibration_gate_eval":{"orientations":sorted(set(cal_oris)-fit_oris),"metrics":cal_eval},"risk_coverage_calibration_eval":gate_rows,"risk_coverage_validation_secondary":val_gate,"notes":["calibration used only for gate uncertainty/threshold after all models frozen","validation selected early-stopping epochs and is secondary diagnostic for gate","formal tests were not loaded"]}
(OUT/"ensemble_gate_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k not in ("risk_coverage_validation_secondary",)},indent=2),flush=True)
