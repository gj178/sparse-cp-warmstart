from __future__ import annotations
import json
from pathlib import Path
import h5py,numpy as np,pandas as pd,torch
from scipy.linalg import logm
import torch.nn as nn
ROOT=Path(r"D:\lunwen");O=ROOT/"results"/"online_feature_capture"
class GRU(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(30,64,batch_first=True);self.head=nn.Linear(64,6)
 def forward(self,x):return self.head(self.gru(x)[0])
def mat(v):
 m=np.zeros(v.shape[:-1]+(3,3));m[...,0,0]=v[...,0];m[...,1,1]=v[...,1];m[...,2,2]=v[...,2];m[...,0,1]=m[...,1,0]=v[...,3];m[...,0,2]=m[...,2,0]=v[...,4];m[...,1,2]=m[...,2,1]=v[...,5];return m
def vec(m):return np.stack([m[...,0,0],m[...,1,1],m[...,2,2],m[...,0,1],m[...,0,2],m[...,1,2]],-1)
def crystal_stress(v,G):return vec(G@mat(v)@np.swapaxes(G,-1,-2))
def sample_stress_from_crystal(v,G):return vec(np.swapaxes(G,-1,-2)@mat(v)@G)
def crystal_strain_eng(v,G):
 m=mat(v);m[...,0,1]=m[...,1,0]=v[...,3]/2;m[...,0,2]=m[...,2,0]=v[...,4]/2;m[...,1,2]=m[...,2,1]=v[...,5]/2;c=G@m@np.swapaxes(G,-1,-2);return np.stack([c[...,0,0],c[...,1,1],c[...,2,2],2*c[...,0,1],2*c[...,0,2],2*c[...,1,2]],-1)
def mises(a):
 a11,a22,a33,a12,a13,a23=a.T;return np.sqrt(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2))
d=pd.read_csv(O/"online_states.csv").sort_values(["kinc","npt"]);K=int(d.kinc.max());N=8
dtime=d.dtime.to_numpy(float).reshape(K,N);dstran=np.stack([d[f"dstran{i}"].to_numpy(float).reshape(K,N) for i in range(1,7)],2);prevS=np.stack([d[f"prev_sigma{i}"].to_numpy(float).reshape(K,N) for i in range(1,7)],2);prevSDV=np.stack([d[f"prev_sdv{i}"].to_numpy(float).reshape(K,N) for i in range(1,13)],2);F=np.zeros((K,N,3,3));G=np.zeros((K,N,3,3))
for t in range(K):
 for ip in range(N):
  row=d[(d.kinc==t+1)&(d.npt==ip+1)].iloc[0];F[t,ip]=np.array([[row[f"dfgrd1_{a}{b}"] for b in [1,2,3]] for a in [1,2,3]]);G[t,ip]=np.array([[row[f"prev_gmat{a}{b}"] for b in [1,2,3]] for a in [1,2,3]])
# Hencky strain from current deformation gradient.
LE=np.zeros((K,N,6))
for t in range(K):
 for ip in range(N):
  H=.5*logm(F[t,ip]@F[t,ip].T).real;LE[t,ip]=[H[0,0],H[1,1],H[2,2],2*H[0,1],2*H[0,2],2*H[1,2]]
ps=crystal_stress(prevS,G);lec=crystal_strain_eng(LE,G);dlec=crystal_strain_eng(dstran,G)
norm=json.loads((ROOT/"results"/"adjustment_v2_corrected"/"train_only_residual_normalizer.json").read_text());fields=["prev_stress_mean","prev_stress_scale","current_LE_mean","current_LE_scale","delta_LE_mean","delta_LE_scale","prev_SDV_mean","prev_SDV_scale","delta_stress_mean","delta_stress_scale"];m_ps,s_ps,m_le,s_le,m_dle,s_dle,m_sd,s_sd,m_ds,s_ds=[np.array(norm[f]) for f in fields]
x=np.concatenate([(ps-m_ps)/s_ps,(lec-m_le)/s_le,(dlec-m_dle)/s_dle,(prevSDV-m_sd)/s_sd],2).astype(np.float32)
# t=0 zero state, then captured accepted increments t=1..K in actual order.
xseq=np.concatenate([np.zeros((1,N,30),np.float32),x],0);inp=torch.from_numpy(xseq.transpose(1,0,2));device=torch.device("cuda")
paths={20261224:ROOT/"models"/"adjustment_v2_corrected"/"gru64_residual.pt",20261226:ROOT/"models"/"ensemble_v2"/"seed_20261226"/"gru64_residual.pt",20261228:ROOT/"models"/"ensemble_v2"/"seed_20261228"/"gru64_residual.pt"}
preds={}
with torch.no_grad():
 for seed,path in paths.items():
  mod=GRU().to(device);mod.load_state_dict(torch.load(path,map_location=device,weights_only=True)["state_dict"]);mod.eval();preds[seed]=(mod(inp.to(device)).cpu().numpy()*s_ds.astype(np.float32)+m_ds.astype(np.float32)).transpose(1,0,2)
# Rotate predicted crystal increment using actual previous lattice orientation and add captured previous stress.
def global_pred(delta):
 p=np.zeros((K+1,N,6),np.float32)
 for t in range(1,K+1):
  for ip in range(N):p[t,ip]=prevS[t-1,ip]+sample_stress_from_crystal(delta[t,ip],G[t-1,ip])
 return p
Pbase=global_pred(preds[20261224]);Pens=np.mean([Pbase,global_pred(preds[20261226]),global_pred(preds[20261228])],axis=0)
with h5py.File(ROOT/"data_raw"/"formal_v1"/"validation"/"validation_dataset_v1.h5","r") as h:S=h["trajectories"]["FV1_0641"]["stress_ip"][:].astype(float);LEref=h["trajectories"]["FV1_0641"]["log_strain_ip"][:].astype(float)
def metric(p):
 e=p[1:]-S[1:];ae=np.abs(e);pm,pt=mises((p[1:]+0*S[1:]).reshape(-1,6)),mises(S[1:].reshape(-1,6));# global pred is already global MPa
 return {"rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.mean(ae)),"mises_rmse":float(np.sqrt(np.mean((pm-pt)**2))),"p95":float(np.percentile(ae,95)),"p99":float(np.percentile(ae,99)),"max":float(ae.max())}
# Offline outputs for same trajectory: first 8 sequences in saved prediction arrays.
off_base=np.load(ROOT/"results"/"adjustment_v2_corrected"/"gru64_residual_validation_predictions_global.npy")[:8].transpose(1,0,2)[:K+1]
V=np.load(ROOT/"results"/"ensemble_v2"/"validation_ensemble_predictions_global.npy");off_eff=V[[0,2,4],:8].mean(axis=0).transpose(1,0,2)[:K+1]
report={"trajectory":"FV1_0641","points":K*N,"hencky_reconstruction_vs_ODB_LE":{"rmse":float(np.sqrt(np.mean((LE-LEref[1:])**2))),"max_abs":float(np.abs(LE-LEref[1:]).max())},"online_single_20261224":metric(Pbase),"offline_single_20261224":metric(off_base),"online_efficient3":metric(Pens),"offline_efficient3":metric(off_eff),"notes":["online features use captured gmatinv_t, prev_sigma_t, gammasum_t and actual DSTRAN","current LE reconstructed from captured DFGRD1 via symmetric log strain","calibration/test not used"]}
(O/"online_model_feature_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8");np.savez_compressed(O/"online_model_predictions_FV1_0641.npz",reference=S.astype(np.float32),online_single=Pbase,online_efficient3=Pens,offline_single=off_base,offline_efficient3=off_eff);print(json.dumps(report,indent=2))

