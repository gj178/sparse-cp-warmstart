"""Audit strict cubic equivariance of Reynolds-averaged v3 seed24."""
from __future__ import annotations
import json
import h5py
import numpy as np
import torch
from train_online_consistent_v3 import ResidualGRU,build_tables
ROOT=__import__("pathlib").Path(__file__).resolve().parents[1];OUT=ROOT/"results"/"online_consistent_v3"
device=torch.device("cuda" if torch.cuda.is_available() else "cpu");norm=json.loads((ROOT/"data_processed"/"online_v3"/"normalizer_v3.json").read_text());mean=np.array(norm["input_mean"]);scale=np.array(norm["input_scale"]);ym=np.array(norm["target_mean"]);ys=np.array(norm["target_scale"])
qs,SMn,EMn,SPn,SGNn=build_tables();SM=torch.tensor(SMn,device=device);SP=torch.tensor(SPn,device=device);SGN=torch.tensor(SGNn,device=device)
S={k:torch.tensor(v,dtype=torch.float32,device=device) for k,v in {"xm":mean,"xs":scale,"ym":ym,"ys":ys}.items()}
def rot(v,q):return torch.einsum("ij,btj->bti",SM[q],v)
def roteng(v,q):
 t=torch.cat([v[...,:3],v[...,3:]/2],-1);r=rot(t,q);return torch.cat([r[...,:3],r[...,3:]*2],-1)
def actx(x,q):
 B,T,_=x.shape;raw=x*S["xs"]+S["xm"];pS=rot(raw[...,:6],q);cur=roteng(raw[...,6:12],q);dd=roteng(raw[...,12:18],q);perm=SP[q].view(1,1,12).expand(B,T,12);sv=raw[...,18:30].gather(2,perm)*SGN[q].view(1,1,12);return torch.cat([(pS-S["xm"][:6])/S["xs"][:6],(cur-S["xm"][6:12])/S["xs"][6:12],(dd-S["xm"][12:18])/S["xs"][12:18],(sv-S["xm"][18:30])/S["xs"][18:30]],-1)
def acty(y,q):return (rot(y*S["ys"]+S["ym"],q)-S["ym"])/S["ys"]
inv=[next(j for j,Q2 in enumerate(qs) if np.allclose(Q2,Q.T)) for Q in qs]
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with h5py.File(ROOT/"data_processed"/"online_v3"/"validation"/"online_v3_sequences.h5","r") as h:
  keys=list(h["trajectories"].keys());T=max(len(h["trajectories"][p]["input_raw"]) for p in keys);X=np.zeros((len(keys)*8,T,30),np.float32);mask=np.zeros((len(keys)*8,T),bool)
  for ti,p in enumerate(keys):
   a=h["trajectories"][p]["input_raw"][:]
   for ip in range(8):X[ti*8+ip,:len(a)]=((a[:,ip]-mean)/scale).astype(np.float32);mask[ti*8+ip,:len(a)]=True
 x=torch.from_numpy(X).to(device);m=torch.from_numpy(mask).to(device)
 model=ResidualGRU().to(device);o=torch.load(ROOT/"models"/"online_consistent_v3"/"cubic_seed20261224"/"gru64.pt",map_location="cpu",weights_only=False);model.load_state_dict(o["state_dict"]);model.eval()
 with torch.no_grad():
  out=[]
  for i in range(0,len(x),64):
   xb=x[i:i+64];y0=model(xb);avg=torch.zeros_like(y0);eq=torch.zeros_like(y0)
   for q in range(24):
    yq=model(actx(xb,q));avg+=acty(yq,inv[q])/24;eq+=(yq-acty(y0,q))**2
   eq/=24;per=torch.sqrt((eq*m[i:i+64].unsqueeze(-1)).sum((0,1))/(m[i:i+64].sum()))*S["ys"];out.append((avg.cpu(),per.cpu()))
  avg=torch.cat([a for a,_ in out]);per=torch.stack([p for _,p in out]).mean(0)
 # Physical reconstruction.
 raw=avg.numpy()*ys+ym;Pg=np.zeros((len(x),T,6),np.float32);truth=torch.zeros_like(avg).cpu();truthG=np.zeros((len(x),T,6),np.float32)
 with h5py.File(ROOT/"data_raw"/"formal_v1"/"validation"/"validation_dataset_v1.h5","r") as h,h5py.File(ROOT/"data_processed"/"online_v3"/"validation"/"online_v3_sequences.h5","r") as hg:
  for ti,p in enumerate(keys):
   a=h["trajectories"][p]["stress_ip"][:].astype(float);G=hg["trajectories"][p]["G"][:].astype(float);TT=len(a)-1
   for ip in range(8):
    prev=np.zeros((T,6));prev[1:TT]=a[1:TT,ip]
    # vectorized inverse rotation G^T d G
    M=np.zeros((TT,3,3));M[:,0,0],M[:,1,1],M[:,2,2],M[:,0,1],M[:,1,0],M[:,0,2],M[:,2,0],M[:,1,2],M[:,2,1]=raw[ti*8+ip,:TT,0],raw[ti*8+ip,:TT,1],raw[ti*8+ip,:TT,2],raw[ti*8+ip,:TT,3],raw[ti*8+ip,:TT,3],raw[ti*8+ip,:TT,4],raw[ti*8+ip,:TT,4],raw[ti*8+ip,:TT,5],raw[ti*8+ip,:TT,5]
    D0=np.swapaxes(G[:,ip],1,2)@M@G[:,ip];Pg[ti*8+ip,:TT]=prev[:TT]+D0.reshape(TT,9)[:,[0,4,8,1,2,5]];truthG[ti*8+ip,:TT]=a[1:,ip]
 mm=mask;e=(Pg-truthG)[mm]
 def mises(a):return np.sqrt(.5*((a[...,0]-a[...,1])**2+(a[...,1]-a[...,2])**2+(a[...,2]-a[...,0])**2)+3*(a[...,3]**2+a[...,4]**2+a[...,5]**2))
 em=mises(Pg[mm])-mises(truthG[mm]);metrics={"n":int(mm.sum()),"component_RMSE_MPa":float(np.sqrt(np.mean(e*e))),"MAE_MPa":float(np.mean(abs(e))),"Mises_RMSE_MPa":float(np.sqrt(np.mean(em*em))),"P99_MPa":float(np.percentile(abs(e),99)),"max_MPa":float(abs(e).max())}
 report={"model":"v3 seed20261224 group average over24 cubic rotations","ordinary_v3_seed24_validation_rmse":3.5732080936431885,"group_average_validation":metrics,"ordinary_model_equivariance_component_RMS_mean_MPa":float(per.mean()),"ordinary_model_equivariance_component_RMS_max_MPa":float(per.max()),"note":"group average is equivariant by construction; ordinary residual is nonzero"}
 (OUT/"equivariance_audit_group_average_v3.json").write_text(json.dumps(report,indent=2));np.save(OUT/"group_averaged_v3_seed24_validation_predictions_global.npy",Pg.astype(np.float32));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
