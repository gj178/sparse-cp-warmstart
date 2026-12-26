from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np,torch
import torch.nn as nn
ROOT=Path(r"D:\lunwen");OUT=ROOT/"results"/"week8"
torch.set_num_threads(1);torch.set_num_interop_threads(1)
class MLP(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(30,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,6))
 def forward(self,x):return self.net(x)
class GRU(nn.Module):
 def __init__(self,h=64):super().__init__();self.gru=nn.GRU(30,h,batch_first=True);self.head=nn.Linear(h,6)
 def forward(self,x):return self.head(self.gru(x)[0])
class LSTM(nn.Module):
 def __init__(self):super().__init__();self.lstm=nn.LSTM(30,64,batch_first=True);self.head=nn.Linear(64,6)
 def forward(self,x):return self.head(self.lstm(x)[0])
def load(model,path):
 ck=torch.load(path,map_location="cpu",weights_only=True);model.load_state_dict(ck["state_dict"]);model.eval();return model
def bench(model,kind=None,loops=5000):
 x=torch.randn(1,1,30)
 with torch.no_grad():
  if kind is None:
   for _ in range(300):model(x[0])
   t=time.perf_counter()
   for _ in range(loops):model(x[0])
  elif kind=="gru":
   h=None
   for _ in range(300):_,h=model.gru(x,h)
   t=time.perf_counter()
   for _ in range(loops):o,h=model.gru(x,h);model.head(o)
  elif kind=="lstm":
   h=None
   for _ in range(300):_,h=model.lstm(x,h)
   t=time.perf_counter()
   for _ in range(loops):o,h=model.lstm(x,h);model.head(o);h=(h[0].detach(),h[1].detach())
 return {"median_us":None,"mean_us":(time.perf_counter()-t)*1e6/loops,"loops":loops}
models={
 "residual_mlp":load(MLP(),ROOT/"models"/"adjustment_v2_corrected"/"mlp_residual.pt"),
 "residual_gru64":load(GRU(64),ROOT/"models"/"adjustment_v2_corrected"/"gru64_residual.pt"),
 "residual_lstm64":load(LSTM(),ROOT/"models"/"week8"/"lstm64"/"lstm64.pt"),
 "residual_gru96":load(GRU(96),ROOT/"models"/"week8"/"gru96"/"gru96.pt"),
}
out={}
out["residual_mlp"]=bench(models["residual_mlp"])
out["residual_gru64"]=bench(models["residual_gru64"],"gru")
out["residual_lstm64"]=bench(models["residual_lstm64"],"lstm")
out["residual_gru96"]=bench(models["residual_gru96"],"gru")
# Measure five sequential GRU64 runs per step as ensemble cost proxy.
extra=[load(GRU(64),ROOT/"models"/"ensemble_v2"/f"seed_{s}"/"gru64_residual.pt") for s in range(20261225,20261229)]
ens=[models["residual_gru64"]]+extra;hs=[None]*5;x=torch.randn(1,1,30)
with torch.no_grad():
 for _ in range(300):
  for i,m in enumerate(ens):o,hs[i]=m.gru(x,hs[i]);m.head(o)
 t=time.perf_counter();loops=5000
 for _ in range(loops):
  outs=[]
  for i,m in enumerate(ens):o,hs[i]=m.gru(x,hs[i]);outs.append(m.head(o))
  torch.stack(outs).mean(0)
out["ensemble_5_gru64"]={"mean_us":(time.perf_counter()-t)*1e6/loops,"loops":loops}
report={"device":"CPU single thread PyTorch 2.5.1 (upper-bound software-runtime proxy; not compiled Fortran UMAT inference)","models":out,"notes":["timing uses batch=1 sequence length=1 and carries recurrent state across calls","Python/PyTorch dispatch overhead is included and is not representative of compiled Fortran inference","actual local Newton savings must be measured separately"]}
(OUT/"cpu_inference_benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
