from __future__ import annotations
import json, platform, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

ROOT=Path(r"D:\lunwen"); OUT=ROOT/"results"/"tuesday"/"gpu_check.json"
report={
 "timestamp_utc":datetime.now(timezone.utc).isoformat(),
 "python":sys.version.split()[0], "platform":platform.platform(),
 "numpy":np.__version__, "torch":torch.__version__,
 "torch_cuda_build":torch.version.cuda, "cudnn":torch.backends.cudnn.version(),
 "cuda_available":torch.cuda.is_available(),
}
if not torch.cuda.is_available():
 report["status"]="failed"; OUT.parent.mkdir(parents=True,exist_ok=True)
 OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
 print(json.dumps(report,indent=2)); raise SystemExit(2)
device=torch.device("cuda"); props=torch.cuda.get_device_properties(device)
torch.manual_seed(20261224); torch.cuda.manual_seed_all(20261224)
model=torch.nn.GRU(16,64,num_layers=1,batch_first=True).to(device)
head=torch.nn.Linear(64,6).to(device)
opt=torch.optim.Adam(list(model.parameters())+list(head.parameters()),lr=1e-3)
x=torch.randn(64,50,16,device=device); target=torch.randn(64,6,device=device)
def step():
 opt.zero_grad(set_to_none=True); y,_=model(x); pred=head(y[:,-1])
 loss=torch.mean((pred-target)**2); loss.backward(); opt.step()
 return float(loss.detach())
for _ in range(20): step()
torch.cuda.synchronize(); start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
start.record(); losses=[step() for _ in range(100)]; end.record(); torch.cuda.synchronize()
elapsed_ms=start.elapsed_time(end)
report.update({
 "status":"passed", "device_count":torch.cuda.device_count(), "device_name":props.name,
 "compute_capability":f"{props.major}.{props.minor}","total_memory_MiB":round(props.total_memory/1024**2,1),
 "benchmark":"GRU(16->64), batch=64, sequence=50, forward+MSE+backward+Adam",
 "warmup_iterations":20,"timed_iterations":100,"elapsed_ms_total":round(elapsed_ms,3),
 "elapsed_ms_per_step":round(elapsed_ms/100,4),"final_training_loss":losses[-1],
 "all_finite":bool(torch.isfinite(torch.tensor(losses)).all()),
 "max_memory_allocated_MiB":round(torch.cuda.max_memory_allocated()/1024**2,1),
 "max_memory_reserved_MiB":round(torch.cuda.max_memory_reserved()/1024**2,1),
})
OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
print(json.dumps(report,indent=2,ensure_ascii=False))
