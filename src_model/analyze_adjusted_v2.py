from __future__ import annotations
import json
from pathlib import Path
import h5py,numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(r"D:\lunwen");A=ROOT/"results"/"adjustment_v2_corrected";W=ROOT/"results"/"week7"
man=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"];val=[x for x in man if x["split"]=="validation"]
ids=[];raw=[];lens=[];fams=[]
with h5py.File(ROOT/"data_raw"/"formal_v1"/"validation"/"validation_dataset_v1.h5","r") as h:
 for x in val:
  a=h["trajectories"][x["trajectory_id"]]["stress_ip"][:]
  for ip in range(8):ids.append(x["trajectory_id"]);raw.append(a[:,ip,:].astype(float));lens.append(len(a));fams.append(x["family"])
pm=np.load(A/"mlp_residual_validation_predictions_global.npy");pg=np.load(A/"gru64_residual_validation_predictions_global.npy")
def vm(a):
 a11,a22,a33,a12,a13,a23=a.T;return np.sqrt(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2))
def calc(pred,idx):
 e=[];t=[];ep=[];tp=[]
 for i in idx:
  n=lens[i];e.append(pred[i,1:n]-raw[i][1:n]);t.append(raw[i][1:n]);ep.append(vm(pred[i,1:n]));tp.append(vm(raw[i][1:n]))
 e=np.concatenate(e);t=np.concatenate(t);ep=np.concatenate(ep);tp=np.concatenate(tp);ve=ep-tp
 return {"component_rmse_MPa":float(np.sqrt(np.mean(e**2))),"component_mae_MPa":float(np.mean(np.abs(e))),"mises_rmse_MPa":float(np.sqrt(np.mean(ve**2))),"mises_mae_MPa":float(np.mean(np.abs(ve))),"mises_r2":float(1-np.sum(ve**2)/np.sum((tp-tp.mean())**2)),"p95_component_abs_MPa":float(np.percentile(np.abs(e),95)),"p99_component_abs_MPa":float(np.percentile(np.abs(e),99)),"max_component_abs_MPa":float(np.abs(e).max())}
rows=[]
persist={}
for fam in sorted(set(fams)):
 idx=[i for i,v in enumerate(fams) if v==fam];persist={}
 # persistence uses previous exact global stress
 for i in idx:
  pass
 # create persistence padded prediction
 pp=np.zeros_like(pg)
 for i in idx:
  n=lens[i];pp[i,1:n]=raw[i][:-1]
 rp=calc(pp,idx);ra=calc(pg,idx);rm=calc(pm,idx)
 rows.append({"family":fam,"point_states":int(sum(lens[i]-1 for i in idx)),"persistence_rmse_MPa":rp["component_rmse_MPa"],"adjusted_gru_rmse_MPa":ra["component_rmse_MPa"],"adjusted_mlp_rmse_MPa":rm["component_rmse_MPa"],"persistence_mises_rmse_MPa":rp["mises_rmse_MPa"],"adjusted_gru_mises_rmse_MPa":ra["mises_rmse_MPa"],"adjusted_gru_mae_MPa":ra["component_mae_MPa"]})
by=pd.DataFrame(rows);by.to_csv(A/"adjusted_by_family.csv",index=False)
# overall comparison
allidx=list(range(len(pg)));pp=np.zeros_like(pg)
for i in range(len(pg)):pp[i,1:lens[i]]=raw[i][:-1]
pers=calc(pp,allidx);adjg=calc(pg,allidx);adjm=calc(pm,allidx)
old=json.loads((W/"baseline_metrics.json").read_text())["models"]
comp=[{"model":"persistence","rmse_MPa":pers["component_rmse_MPa"],"mae_MPa":pers["component_mae_MPa"],"mises_rmse_MPa":pers["mises_rmse_MPa"]},{"model":"old_mlp","rmse_MPa":old["mlp"]["validation_full_rollout"]["overall_component_rmse_MPa"],"mae_MPa":old["mlp"]["validation_full_rollout"]["overall_component_mae_MPa"],"mises_rmse_MPa":old["mlp"]["validation_full_rollout"]["mises_rmse_MPa"]},{"model":"old_gru32","rmse_MPa":old["gru"]["validation_full_rollout"]["overall_component_rmse_MPa"],"mae_MPa":old["gru"]["validation_full_rollout"]["overall_component_mae_MPa"],"mises_rmse_MPa":old["gru"]["validation_full_rollout"]["mises_rmse_MPa"]},{"model":"adjusted_mlp","rmse_MPa":adjm["component_rmse_MPa"],"mae_MPa":adjm["component_mae_MPa"],"mises_rmse_MPa":adjm["mises_rmse_MPa"]},{"model":"adjusted_gru64","rmse_MPa":adjg["component_rmse_MPa"],"mae_MPa":adjg["component_mae_MPa"],"mises_rmse_MPa":adjg["mises_rmse_MPa"]}]
pd.DataFrame(comp).to_csv(A/"adjusted_model_comparison.csv",index=False)
for x in comp:print(x)
print("adjusted_gru",adjg);print("t0_max_abs",float(np.abs(pg[:,0]).max()))
fig,axs=plt.subplots(2,2,figsize=(11.6,8))
ax=axs[0,0];cdf=pd.DataFrame(comp);ax.bar(cdf.model,cdf.rmse_MPa,color=["#7f7f7f","#70ad47","#a5a5a5","#5b9bd5","#1f4e79"]);ax.tick_params(axis="x",rotation=25);ax.set_ylabel("Validation component RMSE (MPa)");ax.set_title("Absolute vs residual/committed-state models");ax.grid(axis="y",alpha=.2)
ax=axs[0,1];xx=np.arange(len(by));ax.bar(xx-.25,by.persistence_rmse_MPa,.5,label="Persistence",color="#7f7f7f");ax.bar(xx+.25,by.adjusted_gru_rmse_MPa,.5,label="Adjusted GRU64",color="#1f4e79");ax.set_xticks(xx);ax.set_xticklabels(by.family,rotation=30,ha="right");ax.set_ylabel("Component RMSE (MPa)");ax.set_title("Residual GRU vs persistence by family");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
ax=axs[1,0];i=0;n=lens[i];t=np.arange(n);ax.plot(t,raw[i][:,0],color="black",lw=2,label="CPFE reference");ax.plot(t,pg[i,:n,0],color="#1f4e79",lw=1.5,label="Adjusted GRU64");ax.set_xlabel("Accepted state index");ax.set_ylabel("S11 (MPa)");ax.set_title(f"{val[0]['trajectory_id']} IP1: {val[0]['family']}");ax.grid(alpha=.2);ax.legend(frameon=False)
ax=axs[1,1];h=pd.read_csv(A/"gru64_residual_history.csv");ax.plot(h.epoch,h.val_component_rmse_MPa,color="#1f4e79",marker="o",ms=3);ax.set_xlabel("Epoch");ax.set_ylabel("Validation component RMSE (MPa)");ax.set_title("Adjusted GRU64 learning curve");ax.grid(alpha=.2)
fig.suptitle("Committed-state crystal-frame residual models: validation results",fontsize=13);fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(A/"adjusted_residual_summary.png",dpi=260)
(A/"adjusted_overall_comparison.json").write_text(json.dumps({"adjusted_gru":adjg,"adjusted_mlp":adjm,"persistence":pers,"t0_max_abs_MPa":float(np.abs(pg[:,0]).max())},indent=2),encoding="utf-8")
