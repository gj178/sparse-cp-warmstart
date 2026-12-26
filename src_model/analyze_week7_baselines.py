from __future__ import annotations
import json
from pathlib import Path
import h5py,numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(r"D:\lunwen");OUT=ROOT/"results"/"week7"
norm=json.loads((ROOT/"data_processed"/"formal_v1"/"train_only_normalizer_v1.json").read_text());mean=np.asarray(norm["mean"][:6]);scale=np.asarray(norm["scale"][:6])
man=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"];val=[x for x in man if x["split"]=="validation"]
ids=[];raw=[];lens=[]
with h5py.File(ROOT/"data_raw"/"formal_v1"/"validation"/"validation_dataset_v1.h5","r") as h:
 for x in val:
  pid=x["trajectory_id"];a=np.transpose(h["trajectories"][pid]["stress_ip"][:],(1,0,2));
  for ip in range(8):ids.append(pid);raw.append(a[ip]);lens.append(len(a[ip]))
predm=np.load(OUT/"mlp_validation_predictions.npy");predg=np.load(OUT/"gru_validation_predictions.npy");L=max(lens)
rows=[]
for fam in sorted(set(x["family"] for x in val)):
 idx=[i for i,(pid) in enumerate(ids) if next(x["family"] for x in val if x["trajectory_id"]==pid)==fam]
 em=[];eg=[];true=[]
 for i in idx:
  n=lens[i];true.append(raw[i][1:]);em.append(predm[i,1:n]-raw[i][1:n]);eg.append(predg[i,1:n]-raw[i][1:n])
 em=np.concatenate(em);eg=np.concatenate(eg);true=np.concatenate(true)
 rows.append({"family":fam,"point_states":int(len(true)),"mlp_component_rmse_MPa":float(np.sqrt(np.mean(em**2))),"gru_component_rmse_MPa":float(np.sqrt(np.mean(eg**2))),"mlp_component_mae_MPa":float(np.mean(np.abs(em))),"gru_component_mae_MPa":float(np.mean(np.abs(eg))),"S11_std_MPa":float(true[:,0].std())})
pd.DataFrame(rows).to_csv(OUT/"baseline_by_family.csv",index=False)
fig,axs=plt.subplots(2,2,figsize=(11.6,8))
ax=axs[0,0]
for name,color in [("mlp","#70ad47"),("gru","#1f4e79")]:
 h=pd.read_csv(OUT/(name+"_training_history.csv"));ax.plot(h.epoch,h.val_full_rmse_MPa,marker="o",ms=3,label=name.upper(),color=color)
ax.set_xlabel("Epoch");ax.set_ylabel("Validation full-rollout component RMSE (MPa)");ax.set_title("Validation-selected learning curves");ax.grid(alpha=.2);ax.legend(frameon=False)
ax=axs[0,1];famdf=pd.DataFrame(rows);xx=np.arange(len(famdf));ax.bar(xx-.18,famdf.mlp_component_rmse_MPa,.36,label="MLP",color="#70ad47");ax.bar(xx+.18,famdf.gru_component_rmse_MPa,.36,label="GRU",color="#1f4e79");ax.set_xticks(xx);ax.set_xticklabels(famdf.family,rotation=30,ha="right");ax.set_ylabel("Component RMSE (MPa)");ax.set_title("Validation error by path family");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
# First validation trajectory, integration point 1, S11.
i0=0;n=lens[i0];t=np.arange(n)
ax=axs[1,0];ax.plot(t,raw[i0][:,0],label="CPFE reference",lw=2,color="black");ax.plot(t,predm[i0,:n,0],label="MLP",color="#70ad47",lw=1.5);ax.plot(t,predg[i0,:n,0],label="GRU",color="#1f4e79",lw=1.5);ax.set_xlabel("Accepted state index");ax.set_ylabel("S11 (MPa)");ax.set_title(f"{val[0]['trajectory_id']} IP1: {val[0]['family']}");ax.grid(alpha=.2);ax.legend(frameon=False)
ax=axs[1,1];h=pd.read_csv(OUT/"gru_training_history.csv");ax.plot(h.epoch,h.train_window_mse_normalized,label="Train window normalized MSE",color="#d97706");ax2=ax.twinx();ax2.plot(h.epoch,h.val_mises_rmse_MPa,label="Validation Mises RMSE",color="#1f4e79");ax.set_xlabel("Epoch");ax.set_ylabel("Training normalized MSE",color="#d97706");ax2.set_ylabel("Validation Mises RMSE (MPa)",color="#1f4e79");ax.set_title("GRU optimization trace");ax.grid(alpha=.2);h1,l1=ax.get_legend_handles_labels();h2,l2=ax2.get_legend_handles_labels();ax.legend(h1+h2,l1+l2,frameon=False,fontsize=8)
fig.suptitle("Week 7 small-sample baselines: pipeline validation (not final model)",fontsize=13);fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(OUT/"baseline_learning_and_errors.png",dpi=260)
print(pd.DataFrame(rows).to_string(index=False))
