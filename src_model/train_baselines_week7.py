from __future__ import annotations
import copy, json, math, random, time
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT=Path(r"D:\lunwen"); OUT=ROOT/"results"/"week7"; MODELS=ROOT/"models"/"week7"
OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
SEED=20261224
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Only train-fitted statistics are loaded. Calibration and formal tests are never opened.
norm=json.loads((ROOT/"data_processed"/"formal_v1"/"train_only_normalizer_v1.json").read_text())
assert norm["fitted_split"]=="train"
mean=np.asarray(norm["mean"],float); scale=np.asarray(norm["scale"],float)
mean_s,scale_s=mean[:6],scale[:6]; mean_le,scale_le=mean[6:12],scale[6:12]

def load_sequences(h5path):
    xs=[]; ys=[]; ids=[]; lengths=[]
    with h5py.File(h5path,"r") as h:
        g=h["trajectories"]
        for pid in g:
            le=np.transpose(g[pid]["log_strain_ip"][:],(1,0,2)).astype(np.float32) # IP,time,6
            st=np.transpose(g[pid]["stress_ip"][:],(1,0,2)).astype(np.float32)
            le_n=(le-mean_le.astype(np.float32))/scale_le.astype(np.float32)
            dle=np.zeros_like(le_n); dle[:,1:,:]=(np.diff(le,axis=1))/scale_le.astype(np.float32)
            x=np.concatenate([le_n,dle],axis=2)
            y=((st-mean_s.astype(np.float32))/scale_s.astype(np.float32))
            for ip in range(8): xs.append(x[ip]); ys.append(y[ip]); ids.append(pid); lengths.append(len(x[ip]))
    return xs,ys,ids,lengths

print("LOAD_TRAIN",flush=True); tx,ty,tids,tlens=load_sequences(ROOT/"data_raw"/"formal_v1"/"train"/"training_dataset_v1.h5")
print("LOAD_VALIDATION",flush=True); vx,vy,vids,vlens=load_sequences(ROOT/"data_raw"/"formal_v1"/"validation"/"validation_dataset_v1.h5")
assert len(tx)==640*8 and len(vx)==160*8
WINDOW=64; STRIDE=48; starts=[]
for si,a in enumerate(tx):
    L=len(a); s=list(range(0,L-WINDOW+1,STRIDE))
    if not s or s[-1]!=L-WINDOW: s.append(L-WINDOW)
    starts += [(si,int(k)) for k in s]
print("TRAIN_SEQUENCES",len(tx),"TRAIN_WINDOWS",len(starts),"VAL_SEQUENCES",len(vx),"DEVICE",device,flush=True)

class WindowData(Dataset):
    def __init__(self,index): self.index=index
    def __len__(self): return len(self.index)
    def __getitem__(self,i):
        si,s=self.index[i]
        return torch.from_numpy(tx[si][s:s+WINDOW]),torch.from_numpy(ty[si][s:s+WINDOW])

class MLPModel(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(12,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,6))
    def forward(self,x): return self.net(x)
class GRUModel(nn.Module):
    def __init__(self):
        super().__init__(); self.gru=nn.GRU(12,32,batch_first=True); self.head=nn.Linear(32,6)
    def forward(self,x): return self.head(self.gru(x)[0])

def pad_validation():
    N=len(vx); L=max(len(a) for a in vx)
    x=np.zeros((N,L,12),np.float32); y=np.zeros((N,L,6),np.float32); mask=np.zeros((N,L),bool)
    for i,(a,b) in enumerate(zip(vx,vy)): n=len(a);x[i,:n]=a;y[i,:n]=b;mask[i,:n]=True;mask[i,0]=False
    return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mask)
vX,vY,vMask=pad_validation()

@torch.no_grad()
def predict_validation(model,kind,batch=64):
    model.eval(); outs=[]
    if kind=="mlp":
        flatX=vX.reshape(-1,12)
        for i in range(0,len(flatX),16384): outs.append(model(flatX[i:i+16384].to(device)).cpu())
        pred=torch.cat(outs).reshape(vX.shape[0],vX.shape[1],6)
    else:
        for i in range(0,len(vX),batch): outs.append(model(vX[i:i+batch].to(device)).cpu())
        pred=torch.cat(outs)
    return (pred.numpy()*scale_s.astype(np.float32)+mean_s.astype(np.float32))

def metrics(pred):
    y=vY.numpy()*scale_s.astype(np.float32)+mean_s.astype(np.float32); mask=vMask.numpy()
    e=pred-y; ev=e[mask]; yv=y[mask]
    comp_rmse=np.sqrt(np.mean(ev**2,axis=0)); comp_mae=np.mean(np.abs(ev),axis=0)
    r2=1-np.sum(ev**2,axis=0)/np.sum((yv-yv.mean(axis=0))**2,axis=0)
    # von Mises from six tensor components.
    def vm(a):
        a11,a22,a33,a12,a13,a23=a.T
        return np.sqrt(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2))
    vp,vt=vm(pred[mask]),vm(y[mask]); ve=vp-vt
    ae=np.abs(ev)
    return {"n_point_states":int(mask.sum()),"overall_component_rmse_MPa":float(np.sqrt(np.mean(ev**2))),"overall_component_mae_MPa":float(np.mean(np.abs(ev))),"component_rmse_MPa":comp_rmse.tolist(),"component_mae_MPa":comp_mae.tolist(),"component_r2":r2.tolist(),"abs_error_p95_MPa":float(np.percentile(ae,95)),"abs_error_p99_MPa":float(np.percentile(ae,99)),"abs_error_max_MPa":float(ae.max()),"mises_rmse_MPa":float(np.sqrt(np.mean(ve**2))),"mises_mae_MPa":float(np.mean(np.abs(ve))),"mises_r2":float(1-np.sum(ve**2)/np.sum((vt-vt.mean())**2)),"mises_p95_abs_error_MPa":float(np.percentile(np.abs(ve),95)),"mises_max_abs_error_MPa":float(np.abs(ve).max())}

def train_model(name,model,kind,epochs,patience):
    ds=WindowData(starts); dl=DataLoader(ds,batch_size=128 if kind=="mlp" else 64,shuffle=True,num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3 if kind=="mlp" else 8e-4,weight_decay=1e-5)
    lossfn=nn.MSELoss(); best=1e9; bad=0; hist=[]; t0=time.time(); model=model.to(device)
    for ep in range(1,epochs+1):
        model.train(); total=0;n=0
        for xb,yb in dl:
            xb=xb.to(device);yb=yb.to(device);opt.zero_grad(set_to_none=True)
            if kind=="mlp": pred=model(xb.reshape(-1,12)); loss=lossfn(pred,yb.reshape(-1,6))
            else: pred=model(xb); loss=lossfn(pred,yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=float(loss.detach())*len(xb);n+=len(xb)
        valpred=predict_validation(model,kind); vm=metrics(valpred)
        row={"epoch":ep,"train_window_mse_normalized":total/n,"val_full_rmse_MPa":vm["overall_component_rmse_MPa"],"val_mises_rmse_MPa":vm["mises_rmse_MPa"],"elapsed_s":time.time()-t0};hist.append(row);print("EPOCH",name,json.dumps(row),flush=True)
        if vm["overall_component_rmse_MPa"]<best:
            best=vm["overall_component_rmse_MPa"];best_ep=ep;bad=0;best_state=copy.deepcopy(model.state_dict());best_pred=valpred
        else: bad+=1
        if bad>=patience: break
    model.load_state_dict(best_state); return model,best_pred,best_ep,hist,time.time()-t0

ds=WindowData(starts)
# Small-sample overfit smoke test before the real budget.
small=torch.utils.data.Subset(ds,list(range(min(256,len(starts))))); smoke_dl=DataLoader(small,batch_size=64,shuffle=True)
smoke={}
for name,kind in [("mlp","mlp"),("gru","gru")]:
    m=(MLPModel() if kind=="mlp" else GRUModel()).to(device); opt=torch.optim.Adam(m.parameters(),lr=3e-3); vals=[]
    for step in range(30):
        xb,yb=next(iter(smoke_dl));xb=xb.to(device);yb=yb.to(device);opt.zero_grad(set_to_none=True)
        pred=m(xb.reshape(-1,12)) if kind=="mlp" else m(xb); loss=nn.functional.mse_loss(pred,yb.reshape(-1,6) if kind=="mlp" else yb);loss.backward();opt.step()
        if step in (0,29): vals.append(float(loss.detach()))
    smoke[name]={"initial_loss":vals[0],"final_loss":vals[1],"decreased":vals[1]<vals[0]}
(OUT/"small_sample_overfit_smoke.json").write_text(json.dumps(smoke,indent=2),encoding="utf-8");print("SMOKE",json.dumps(smoke),flush=True)

results={}
for name,kind,model,epochs,patience in [("mlp","mlp",MLPModel(),15,4),("gru","gru",GRUModel(),25,5)]:
    print("TRAIN_START",name,"parameters",sum(p.numel() for p in model.parameters()),flush=True)
    bestm,bestpred,best_ep,hist,elapsed=train_model(name,model,kind,epochs,patience)
    torch.save({"state_dict":bestm.state_dict(),"kind":kind,"input_dim":12,"output_dim":6,"seed":SEED,"best_epoch":best_ep},MODELS/(name+"_baseline.pt"))
    pd.DataFrame(hist).to_csv(OUT/(name+"_training_history.csv"),index=False)
    results[name]={"kind":kind,"parameters":sum(p.numel() for p in model.parameters()),"best_epoch":best_ep,"elapsed_s":elapsed,"validation_full_rollout":metrics(bestpred)}
    np.save(OUT/(name+"_validation_predictions.npy"),bestpred.astype(np.float32))
(OUT/"baseline_metrics.json").write_text(json.dumps({"seed":SEED,"device":str(device),"train_sequences":len(tx),"train_windows":len(starts),"window_length":WINDOW,"window_stride":STRIDE,"validation_sequences":len(vx),"calibration_or_test_loaded":False,"models":results},indent=2),encoding="utf-8")
print("BASELINES_COMPLETE",json.dumps(results,indent=2),flush=True)

