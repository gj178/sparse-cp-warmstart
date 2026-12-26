from __future__ import annotations
import copy,json,math,random,time
from pathlib import Path
ROOT=Path(r"D:\lunwen");BASE=ROOT/"results"/"distillation_v2";BASE.mkdir(parents=True,exist_ok=True);MODELS=ROOT/"models"/"distillation_v2";MODELS.mkdir(parents=True,exist_ok=True)
# Execute only the verified data/normalization preparation prefix from the corrected trainer.
src=Path(ROOT/"src_model"/"train_adjusted_v2_corrected.py").read_text(encoding="utf-8-sig");prefix=src.split("WINDOW=120;STRIDE=60")[0];ns={};exec(compile(prefix,str(ROOT/"src_model"/"train_adjusted_v2_corrected.py"),"exec"),ns)
import torch,numpy as np,pandas as pd,torch.nn as nn
device=ns["device"];tx=ns["tx"];ty=ns["ty"];vx=ns["vx"];vy=ns["vy"];vrs=ns["vrs"];vlens=ns["vlens"];valraw=ns["valraw"];s_ds=ns["s_ds"];m_ds=ns["m_ds"];sample_increment=ns["sample_increment"];mises_tensor=ns["mises_tensor"]
SEED=20261224;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
class StudentGRU(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(30,64,batch_first=True);self.head=nn.Linear(64,6)
 def forward(self,x):return self.head(self.gru(x)[0])
# Frozen five teachers.
paths=[ROOT/"models"/"adjustment_v2_corrected"/"gru64_residual.pt"]+[ROOT/"models"/"ensemble_v2"/f"seed_{s}"/"gru64_residual.pt" for s in range(20261225,20261229)]
teachers=[]
for p in paths:
 m=StudentGRU();ck=torch.load(p,map_location="cpu",weights_only=True);m.load_state_dict(ck["state_dict"]);m.eval().to(device);teachers.append(m)
# Full-sequence padded training data: preserves committed-state history unlike reset windows.
N=len(tx);L=max(map(len,tx));xall=torch.zeros((N,L,30),device=device);yall=torch.zeros((N,L,6),device=device);mask=torch.zeros((N,L),dtype=torch.bool,device=device)
for i,(a,b) in enumerate(zip(tx,ty)):n=len(a);xall[i,:n]=torch.from_numpy(a);yall[i,:n]=torch.from_numpy(b);mask[i,:n]=True
soft=torch.zeros_like(yall)
with torch.no_grad():
 for i in range(0,N,64):
  xb=xall[i:i+64]
  for m in teachers:soft[i:i+64]+=m(xb)/len(teachers)
 msk=mask.clone();msk[:,0]=False;soft[~msk]=0;yall[~msk]=0
# Zero-load condition for both hard and teacher targets at t=0.
soft[:,0]=0;yall[:,0]=0
print("TEACHER_SOFT_READY",N,L,flush=True)
# Validation padded inputs.
Nv=len(vx);Lv=max(map(len,vx));vX=torch.zeros((Nv,Lv,30),device=device);vMask=torch.zeros((Nv,Lv),dtype=torch.bool,device=device)
for i,(a,b) in enumerate(zip(vx,vy)):n=len(a);vX[i,:n]=torch.from_numpy(a);vMask[i,:n]=True;vMask[i,0]=False
scale_t=torch.tensor(s_ds,dtype=torch.float32,device=device);mean_t=torch.tensor(m_ds,dtype=torch.float32,device=device)
@torch.no_grad()
def predict_global(model,batch=64):
 model.eval();pn=[]
 for i in range(0,Nv,batch):pn.append(model(vX[i:i+batch]))
 p=torch.cat(pn).cpu().numpy()*s_ds.astype(np.float32)+m_ds.astype(np.float32);pred=np.zeros((Nv,Lv,6),np.float32);pg=np.zeros((Nv,Lv,6),np.float32)
 for i in range(Nv):
  n=vlens[i];sg=valraw[i//8]["S_global"][:,i%8,:];pg[i,1:n]=sg[:-1];pred[i,:n]=pg[i,:n]+sample_increment(p[i,:n],vrs[i]);pred[i,0]=0
 return pred
def metric(pred):
 y=np.zeros_like(pred);maskv=vMask.cpu().numpy()
 for i in range(Nv):y[i,:vlens[i]]=valraw[i//8]["S_global"][:,i%8,:]
 e=(pred-y)[maskv];yv=y[maskv];vp,vt=mises_tensor(pred[maskv]),mises_tensor(yv);ve=vp-vt;ae=np.abs(e)
 return {"rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.mean(ae)),"mises_rmse":float(np.sqrt(np.mean(ve**2))),"mises_r2":float(1-np.sum(ve**2)/np.sum((vt-vt.mean())**2)),"p95":float(np.percentile(ae,95)),"p99":float(np.percentile(ae,99)),"max":float(ae.max())}
student=StudentGRU().to(device);opt=torch.optim.AdamW(student.parameters(),lr=8e-4,weight_decay=1e-5);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=3);best=1e9;bad=0;hist=[];t0=time.time();patience=15;epochs=120
for ep in range(1,epochs+1):
 student.train();perm=torch.randperm(N,device=device);tot=0
 for i in range(0,N,64):
  idx=perm[i:i+64];pred=student(xall[idx]);mk=mask[idx];pk=pred[mk];yk=yall[idx][mk];sk=soft[idx][mk];mse_t=torch.mean((pk-yk)**2);mse_s=torch.mean((pk-sk)**2);loss=.3*mse_t+.7*mse_s;opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(student.parameters(),1.0);opt.step();tot+=float(loss.detach())
 pp=predict_global(student);mm=metric(pp);row={"epoch":ep,"train_loss":tot/math.ceil(N/64),"val_rmse":mm["rmse"],"val_mae":mm["mae"],"val_mises_rmse":mm["mises_rmse"],"elapsed_s":time.time()-t0};hist.append(row);print("DISTILL_EPOCH",json.dumps(row),flush=True);sched.step(mm["rmse"])
 if mm["rmse"]<best:best=mm["rmse"];best_ep=ep;bad=0;best_state=copy.deepcopy(student.state_dict());bestpred=pp;bestm=mm
 else:bad+=1
 if bad>=patience:break
student.load_state_dict(best_state);torch.save({"state_dict":student.state_dict(),"kind":"gru","variant":"distilled_5_teacher_gru64","input_dim":30,"output_dim":6,"residual":True,"frame":"initial-crystal-engineering-strain-corrected","seed":SEED,"best_epoch":best_ep},MODELS/"student_gru64.pt");pd.DataFrame(hist).to_csv(BASE/"distillation_history.csv",index=False);np.save(BASE/"student_validation_predictions_global.npy",bestpred.astype(np.float32));res={"variant":"distilled_gru64","teacher_ensemble_rmse_reference":3.445544943211864,"best_epoch":best_ep,"elapsed_s":time.time()-t0,"validation":bestm,"parameters":sum(p.numel() for p in student.parameters()),"training_targets":"0.3 hard true + 0.7 frozen five-teacher soft, full padded train sequences","calibration_or_test_loaded":False};(BASE/"distillation_metrics.json").write_text(json.dumps(res,indent=2),encoding="utf-8");print("DISTILL_COMPLETE",json.dumps(res),flush=True)
