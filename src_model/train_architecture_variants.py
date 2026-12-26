from __future__ import annotations
import copy,json,math,random,time,os
from pathlib import Path
import h5py,numpy as np,pandas as pd,torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader

ROOT=Path(r"D:\lunwen");VARIANT=os.environ.get("VARIANT","lstm64");SEED=int(os.environ.get("VARIANT_SEED","20261224"));OUT=ROOT/"results"/"week8"/VARIANT;OUT.mkdir(parents=True,exist_ok=True)
MODELS=ROOT/"models"/"week8"/VARIANT;MODELS.mkdir(parents=True,exist_ok=True)
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
case_by_id={x["trajectory_id"]:x for x in manifest}

def oxford_matrix(e):
    phi1,Phi,phi2=np.radians(e);c1,c2,s1,s2,cp,sp=np.cos(phi1),np.cos(phi2),np.sin(phi1),np.sin(phi2),np.cos(Phi),np.sin(Phi)
    return np.array([[c1*c2-s1*s2*cp,s1*c2+c1*s2*cp,s2*sp],[-c1*s2-s1*c2*cp,-s1*s2+c1*c2*cp,c2*sp],[s1*sp,-c1*sp,cp]],float)
def vec_to_mat(v):
    # last dimension six tensor components
    out=np.empty(v.shape[:-1]+(3,3),float);out[...,0,0]=v[...,0];out[...,1,1]=v[...,1];out[...,2,2]=v[...,2];out[...,0,1]=out[...,1,0]=v[...,3];out[...,0,2]=out[...,2,0]=v[...,4];out[...,1,2]=out[...,2,1]=v[...,5];return out
def mat_to_vec(m):
    return np.stack([m[...,0,0],m[...,1,1],m[...,2,2],m[...,0,1],m[...,0,2],m[...,1,2]],axis=-1)
def crystal_stress(v,R): return mat_to_vec(np.matmul(np.matmul(R.T,vec_to_mat(v)),R))
def crystal_strain_engineering(v,R):
    # Abaqus/Oxford output LE12, LE13, LE23 are engineering shear strains.
    m=vec_to_mat(v);m[...,0,1]=m[...,1,0]=v[...,3]/2.0;m[...,0,2]=m[...,2,0]=v[...,4]/2.0;m[...,1,2]=m[...,2,1]=v[...,5]/2.0
    c=np.matmul(np.matmul(R.T,m),R);return np.stack([c[...,0,0],c[...,1,1],c[...,2,2],2*c[...,0,1],2*c[...,0,2],2*c[...,1,2]],axis=-1)
def sample_increment(dv,R): return mat_to_vec(np.matmul(np.matmul(R,vec_to_mat(dv)),R.T))
def mises_tensor(a):
    a11,a22,a33,a12,a13,a23=a[...,0],a[...,1],a[...,2],a[...,3],a[...,4],a[...,5]
    return np.sqrt(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2))

def load_raw(split):
    fname="training_dataset_v1.h5" if split=="train" else split+"_dataset_v1.h5"
    path=ROOT/"data_raw"/"formal_v1"/split/fname;data=[]
    with h5py.File(path,"r") as h:
        for pid in h["trajectories"]:
            c=case_by_id[pid];R=oxford_matrix(c["euler_deg"]);g=h["trajectories"][pid]
            s=g["stress_ip"][:].astype(np.float64);le=g["log_strain_ip"][:].astype(np.float64);sdv=g["sdv_ip"][:].astype(np.float64)
            sc=crystal_stress(s,R);lec=crystal_strain_engineering(le,R);data.append({"id":pid,"family":c["family"],"R":R,"S_global":s,"S_c":sc,"LE_c":lec,"SDV":sdv})
    return data
print("LOAD_TRAIN_VALIDATION",flush=True);trainraw=load_raw("train");valraw=load_raw("validation")
# Train-only statistics: previous stress, current LE, LE increment, previous SDV; target stress increment.
ps=[];le=[];dle=[];sd=[];ds=[]
for d in trainraw:
    sc=d["S_c"];lec=d["LE_c"];sdv=d["SDV"];F=len(sc)
    prevS=np.zeros_like(sc);prevS[1:]=sc[:-1]
    prevSDV=np.zeros_like(sdv);prevSDV[1:]=sdv[:-1]
    deltaLE=np.zeros_like(lec);deltaLE[1:]=lec[1:]-lec[:-1]
    target=np.zeros_like(sc);target[1:]=sc[1:]-sc[:-1]
    ps.append(prevS.reshape(-1,6));le.append(lec.reshape(-1,6));dle.append(deltaLE.reshape(-1,6));sd.append(prevSDV.reshape(-1,12));ds.append(target[1:].reshape(-1,6))
ps=np.concatenate(ps);le=np.concatenate(le);dle=np.concatenate(dle);sd=np.concatenate(sd);ds=np.concatenate(ds)
def stats(a,floor=1e-8):
    mu=a.mean(axis=0);sig=np.maximum(a.std(axis=0),floor);return mu,sig
m_ps,s_ps=stats(ps);m_le,s_le=stats(le);m_dle,s_dle=stats(dle);m_sd,s_sd=stats(sd);m_ds,s_ds=stats(ds)
normalizer={"version":2,"fitted_split":"train","description":"Residual crystal-frame input and stress-increment output statistics","prev_stress_mean":m_ps.tolist(),"prev_stress_scale":s_ps.tolist(),"current_LE_mean":m_le.tolist(),"current_LE_scale":s_le.tolist(),"delta_LE_mean":m_dle.tolist(),"delta_LE_scale":s_dle.tolist(),"prev_SDV_mean":m_sd.tolist(),"prev_SDV_scale":s_sd.tolist(),"delta_stress_mean":m_ds.tolist(),"delta_stress_scale":s_ds.tolist(),"train_point_rows_inputs":int(len(ps)),"train_point_rows_delta_targets":int(len(ds)),"validation_or_test_rows_used":0}
(OUT/"train_only_residual_normalizer.json").write_text(json.dumps(normalizer,indent=2),encoding="utf-8")

def make_sequences(raw):
    xs=[];ys=[];ids=[];lens=[];Rs=[]
    for d in raw:
        sc=d["S_c"];lec=d["LE_c"];sdv=d["SDV"];F=len(sc);prevS=np.zeros_like(sc);prevS[1:]=sc[:-1];prevSDV=np.zeros_like(sdv);prevSDV[1:]=sdv[:-1];dlec=np.zeros_like(lec);dlec[1:]=lec[1:]-lec[:-1];target=np.zeros_like(sc);target[1:]=sc[1:]-sc[:-1]
        pS=(prevS-m_ps)/s_ps; cur=(lec-m_le)/s_le; dd=(dlec-m_dle)/s_dle; sv=(prevSDV-m_sd)/s_sd; tt=(target-m_ds)/s_ds
        x=np.concatenate([pS,cur,dd,sv],axis=2).astype(np.float32);y=tt.astype(np.float32)
        for ip in range(8):xs.append(x[:,ip,:]);ys.append(y[:,ip,:]);ids.append(d["id"]);lens.append(F);Rs.append(d["R"])
    return xs,ys,ids,lens,Rs
print("BUILD_SEQUENCES",flush=True);tx,ty,tids,tlens,trs=make_sequences(trainraw);vx,vy,vids,vlens,vrs=make_sequences(valraw)
WINDOW=120;STRIDE=60;starts=[]
for si,a in enumerate(tx):
    L=len(a);s=list(range(0,L-WINDOW+1,STRIDE)) if L>=WINDOW else []
    if not s or s[-1]!=L-WINDOW:s.append(L-WINDOW)
    starts += [(si,int(k)) for k in s]
print("DATA",len(tx),len(vx),len(starts),"DEVICE",device,flush=True)
class WindowData(Dataset):
    def __init__(self,index):self.index=index
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        si,s=self.index[i];return torch.from_numpy(tx[si][s:s+WINDOW]),torch.from_numpy(ty[si][s:s+WINDOW])
class ResidualMLP(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(30,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,6))
    def forward(self,x):return self.net(x)
class ResidualGRU(nn.Module):
    def __init__(self):super().__init__();self.gru=nn.GRU(30,64,batch_first=True);self.head=nn.Linear(64,6)
    def forward(self,x):return self.head(self.gru(x)[0])
class ResidualLSTM(nn.Module):
    def __init__(self):super().__init__();self.lstm=nn.LSTM(30,64,batch_first=True);self.head=nn.Linear(64,6)
    def forward(self,x):return self.head(self.lstm(x)[0])
class ResidualGRU96(nn.Module):
    def __init__(self):super().__init__();self.gru=nn.GRU(30,96,batch_first=True);self.head=nn.Linear(96,6)
    def forward(self,x):return self.head(self.gru(x)[0])

def pad_validation():
    N=len(vx);L=max(map(len,vx));x=np.zeros((N,L,30),np.float32);y=np.zeros((N,L,6),np.float32);mask=np.zeros((N,L),bool)
    for i,(a,b) in enumerate(zip(vx,vy)):n=len(a);x[i,:n]=a;y[i,:n]=b;mask[i,:n]=True;mask[i,0]=False
    return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mask)
vX,vY,vMask=pad_validation()

@torch.no_grad()
def predict(model,kind,batch=64):
    model.eval();outs=[]
    if kind=="mlp":
        flat=vX.reshape(-1,30)
        for i in range(0,len(flat),16384):outs.append(model(flat[i:i+16384].to(device)).cpu())
        p=torch.cat(outs).reshape(vX.shape[0],vX.shape[1],6).numpy()
    else:
        for i in range(0,len(vX),batch):outs.append(model(vX[i:i+batch].to(device)).cpu())
        p=torch.cat(outs).numpy()
    pred_delta_c=p*s_ds.astype(np.float32)+m_ds.astype(np.float32);N,L,_=pred_delta_c.shape
    pred_global=np.zeros((N,L,6),np.float32);prevG=np.zeros((N,L,6),np.float32);residual=np.zeros((N,L,6),np.float32)
    for i in range(N):
        R=vrs[i];n=vlens[i];prevG[i,0]=0
        # Previous committed stress for this specific IP.
        sg=valraw[i//8]["S_global"][:,i%8,:];prevG[i,0]=0
        if n>1:prevG[i,1:n]=sg[:-1]
        pred_global[i]=prevG[i]+sample_increment(pred_delta_c[i],R)
        pred_global[i,0]=0.0  # hard zero-load condition at undeformed initial state
    return pred_global
def metrics(pred):
    y=np.zeros_like(pred);mask=vMask.numpy()
    for i in range(len(pred)):
        n=vlens[i];y[i,:n]=valraw[i//8]["S_global"][:,i%8,:]
    e=(pred-y)[mask];yv=y[mask];comp_rmse=np.sqrt(np.mean(e**2,axis=0));comp_mae=np.mean(np.abs(e),axis=0);r2=1-np.sum(e**2,axis=0)/np.sum((yv-yv.mean(axis=0))**2,axis=0);vp,vt=mises_tensor(pred[mask]),mises_tensor(yv);ve=vp-vt;ae=np.abs(e)
    return {"n_point_states":int(mask.sum()),"overall_component_rmse_MPa":float(np.sqrt(np.mean(e**2))),"overall_component_mae_MPa":float(np.mean(np.abs(e))),"component_rmse_MPa":comp_rmse.tolist(),"component_mae_MPa":comp_mae.tolist(),"component_r2":r2.tolist(),"abs_error_p95_MPa":float(np.percentile(ae,95)),"abs_error_p99_MPa":float(np.percentile(ae,99)),"abs_error_max_MPa":float(ae.max()),"mises_rmse_MPa":float(np.sqrt(np.mean(ve**2))),"mises_mae_MPa":float(np.mean(np.abs(ve))),"mises_r2":float(1-np.sum(ve**2)/np.sum((vt-vt.mean())**2)),"mises_p95_abs_error_MPa":float(np.percentile(np.abs(ve),95)),"mises_max_abs_error_MPa":float(np.abs(ve).max())}

def loss_fn(pred,y):
    mse=torch.mean((pred-y)**2)
    # Mises of reconstructed physical stress increments, normalized by training increment Mises RMS.
    def vm_norm(z):
        raw=z*s_ds_t+dm_t;a11,a22,a33,a12,a13,a23=raw[...,0],raw[...,1],raw[...,2],raw[...,3],raw[...,4],raw[...,5]
        return torch.sqrt(torch.clamp(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2),min=1e-16))/mises_delta_rms
    return mse+0.15*torch.mean((vm_norm(pred)-vm_norm(y))**2)
dm_t=torch.tensor(m_ds,dtype=torch.float32,device=device);s_ds_t=torch.tensor(s_ds,dtype=torch.float32,device=device)
mises_delta_rms=max(float(np.sqrt(np.mean(mises_tensor(ds)**2))),1e-6)

def train(name,model,kind,epochs,patience):
    dsloader=DataLoader(WindowData(starts),batch_size=128 if kind=="mlp" else 64,shuffle=True,num_workers=0);opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-5);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=3);best=1e9;bad=0;hist=[];t0=time.time();model=model.to(device)
    for ep in range(1,epochs+1):
        model.train();tot=0;n=0
        for xb,yb in dsloader:
            xb=xb.to(device);yb=yb.to(device);opt.zero_grad(set_to_none=True);pred=model(xb.reshape(-1,30)) if kind=="mlp" else model(xb);loss=loss_fn(pred,yb.reshape(-1,6) if kind=="mlp" else yb);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();tot+=float(loss.detach())*len(xb);n+=len(xb)
        pp=predict(model,kind);mm=metrics(pp);vloss=mm["overall_component_rmse_MPa"];row={"epoch":ep,"train_loss":tot/n,"val_component_rmse_MPa":vloss,"val_mises_rmse_MPa":mm["mises_rmse_MPa"],"elapsed_s":time.time()-t0};hist.append(row);print("ADJ_EPOCH",name,json.dumps(row),flush=True);sched.step(vloss)
        if vloss<best:best=vloss;best_ep=ep;bad=0;best_state=copy.deepcopy(model.state_dict());bestpred=pp
        else:bad+=1
        if bad>=patience:break
    model.load_state_dict(best_state);return model,bestpred,best_ep,hist,time.time()-t0

# Quick overfit smoke on 256 windows.
ds_smoke=WindowData(starts[:256]);smoke={}
for name,model,kind in [("mlp",ResidualMLP(),"mlp"),("gru",ResidualGRU(),"gru")]:
    model=model.to(device);opt=torch.optim.Adam(model.parameters(),lr=3e-3);vals=[]
    for st in range(30):
        xb,yb=next(iter(DataLoader(ds_smoke,batch_size=64,shuffle=True)));xb=xb.to(device);yb=yb.to(device);opt.zero_grad(set_to_none=True);pr=model(xb.reshape(-1,30)) if kind=="mlp" else model(xb);lo=loss_fn(pr,yb.reshape(-1,6) if kind=="mlp" else yb);lo.backward();opt.step()
        if st in (0,29):vals.append(float(lo.detach()))
    smoke[name]={"initial_loss":vals[0],"final_loss":vals[1],"decreased":vals[1]<vals[0]}
(OUT/"overfit_smoke.json").write_text(json.dumps(smoke,indent=2),encoding="utf-8");print("ADJ_SMOKE",json.dumps(smoke),flush=True)
name,model,kind,epochs,patience=("lstm64",ResidualLSTM(),"gru",120,15) if VARIANT=="lstm64" else ("gru96",ResidualGRU96(),"gru",120,15)
print("ARCH_START",VARIANT,"seed",SEED,"params",sum(p.numel() for p in model.parameters()),flush=True);m,p,ep,hist,dt=train(name,model,kind,epochs,patience);torch.save({"state_dict":m.state_dict(),"kind":kind,"variant":VARIANT,"input_dim":30,"output_dim":6,"residual":True,"frame":"initial-crystal-engineering-strain-corrected","seed":SEED,"best_epoch":ep},MODELS/(name+".pt"));pd.DataFrame(hist).to_csv(OUT/(name+"_history.csv"),index=False);np.save(OUT/(name+"_validation_predictions_global.npy"),p.astype(np.float32));res={"variant":VARIANT,"seed":SEED,"device":str(device),"parameters":sum(q.numel() for q in m.parameters()),"best_epoch":ep,"elapsed_s":dt,"validation":metrics(p),"train_sequences":len(tx),"train_windows":len(starts),"window":WINDOW,"stride":STRIDE,"calibration_or_test_loaded":False};(OUT/"metrics.json").write_text(json.dumps(res,indent=2),encoding="utf-8");print("ARCH_COMPLETE",json.dumps(res),flush=True)
