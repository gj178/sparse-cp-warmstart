from __future__ import annotations
import json
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(r"D:\lunwen");O=ROOT/"results"/"week8";O.mkdir(parents=True,exist_ok=True)
ad=json.loads((ROOT/"results"/"adjustment_v2_corrected"/"adjusted_metrics.json").read_text())["models"]
ens=json.loads((ROOT/"results"/"ensemble_v2"/"ensemble_gate_report.json").read_text())["validation"]
lstm=json.loads((O/"lstm64"/"metrics.json").read_text());gru96=json.loads((O/"gru96"/"metrics.json").read_text());cpu=json.loads((O/"cpu_inference_benchmark.json").read_text())["models"]
rows=[
 {"model":"residual_mlp_v2","params":ad["mlp_residual"]["parameters"],"best_epoch":ad["mlp_residual"]["best_epoch"],"val_rmse":ad["mlp_residual"]["validation"]["overall_component_rmse_MPa"],"val_mae":ad["mlp_residual"]["validation"]["overall_component_mae_MPa"],"val_mises_rmse":ad["mlp_residual"]["validation"]["mises_rmse_MPa"],"val_p95":ad["mlp_residual"]["validation"]["abs_error_p95_MPa"],"cpu_pytorch_us":cpu["residual_mlp"]["mean_us"]},
 {"model":"residual_gru64_single","params":ad["gru64_residual"]["parameters"],"best_epoch":ad["gru64_residual"]["best_epoch"],"val_rmse":ad["gru64_residual"]["validation"]["overall_component_rmse_MPa"],"val_mae":ad["gru64_residual"]["validation"]["overall_component_mae_MPa"],"val_mises_rmse":ad["gru64_residual"]["validation"]["mises_rmse_MPa"],"val_p95":ad["gru64_residual"]["validation"]["abs_error_p95_MPa"],"cpu_pytorch_us":cpu["residual_gru64"]["mean_us"]},
 {"model":"residual_lstm64","params":lstm["parameters"],"best_epoch":lstm["best_epoch"],"val_rmse":lstm["validation"]["overall_component_rmse_MPa"],"val_mae":lstm["validation"]["overall_component_mae_MPa"],"val_mises_rmse":lstm["validation"]["mises_rmse_MPa"],"val_p95":lstm["validation"]["abs_error_p95_MPa"],"cpu_pytorch_us":cpu["residual_lstm64"]["mean_us"]},
 {"model":"residual_gru96","params":gru96["parameters"],"best_epoch":gru96["best_epoch"],"val_rmse":gru96["validation"]["overall_component_rmse_MPa"],"val_mae":gru96["validation"]["overall_component_mae_MPa"],"val_mises_rmse":gru96["validation"]["mises_rmse_MPa"],"val_p95":gru96["validation"]["abs_error_p95_MPa"],"cpu_pytorch_us":cpu["residual_gru96"]["mean_us"]},
 {"model":"ensemble_5_gru64","params":5*ad["gru64_residual"]["parameters"],"best_epoch":None,"val_rmse":ens["rmse"],"val_mae":ens["mae"],"val_mises_rmse":ens["mises_rmse"],"val_p95":ens["p95_abs_component"],"cpu_pytorch_us":cpu["ensemble_5_gru64"]["mean_us"],}
]
df=pd.DataFrame(rows);df.to_csv(O/"architecture_comparison.csv",index=False);print(df.to_string(index=False))
fig,axs=plt.subplots(1,3,figsize=(14,4.6))
x=np.arange(len(df));ax=axs[0];ax.bar(x-.25,df.val_rmse,.5,label="Component RMSE",color="#1f4e79");ax.bar(x+.25,df.val_mises_rmse,.5,label="Mises RMSE",color="#70ad47");ax.set_xticks(x);ax.set_xticklabels(df.model,rotation=25,ha="right");ax.set_ylabel("MPa");ax.set_title("Validation error");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,fontsize=8)
ax=axs[1];ax.bar(df.model,df.val_mae,color="#d97706");ax.set_xticks(x);ax.set_xticklabels(df.model,rotation=25,ha="right");ax.set_ylabel("Component MAE (MPa)");ax.set_title("Validation MAE");ax.grid(axis="y",alpha=.2)
ax=axs[2];ax.bar(df.model,df.cpu_pytorch_us,color="#7f7f7f");ax.set_xticks(x);ax.set_xticklabels(df.model,rotation=25,ha="right");ax.set_ylabel("µs per recurrent step");ax.set_title("Single-thread PyTorch CPU proxy");ax.grid(axis="y",alpha=.2)
fig.suptitle("Week 8 residual architecture comparison (validation only)");fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(O/"architecture_comparison.png",dpi=240)
