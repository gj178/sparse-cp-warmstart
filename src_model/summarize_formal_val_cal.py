from __future__ import annotations
import json, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(r"D:\lunwen"); sys.path.insert(0,str(ROOT/"src_model"))
from summarize_pilot import deformation_from_nodes, msg_summary
from summarize_formal_train import path_error
OUT=ROOT/"results"/"week6"; manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
def summarize(split):
 cases=[x for x in manifest if x["split"]==split]; npzdir=ROOT/"data_raw"/"formal_v1"/split/"npz"; metadir=OUT/(split+"_meta"); h5path=ROOT/"data_raw"/"formal_v1"/split/(split+"_dataset_v1.h5"); runroot=ROOT/"abaqus"/"formal_v1"/"runs"
 rows=[]; t0=time.time()
 with h5py.File(h5path,"w") as h5:
  h5.attrs["dataset_version"]="formal_v1.0";h5.attrs["split"]=split;h5.attrs["planned_trajectories"]=len(cases);gt=h5.create_group("trajectories")
  for idx,c in enumerate(cases,1):
   pid=c["trajectory_id"];z=np.load(npzdir/(pid+".npz"));F,lab=deformation_from_nodes(z["region_names"],z["U_node"]);msg=msg_summary(runroot/pid/(pid+".msg"));finite=bool(all(np.isfinite(z[k]).all() for k in z.files if k!="region_names"));perr=path_error(F,z["time"],c["path"]);right=[lab[i] for i in [2,3,6,7]];u1=z["U_node"][:,right,0].mean(axis=1)
   row={"trajectory_id":pid,"family":c["family"],"orientation_id":c["orientation_id"],"orientation_pool":c["orientation_pool"],"frames":len(z["time"]),"accepted_states":len(z["time"])-1,"target_increments":c["path"]["target_increments"],"duration_s":c["path"]["duration_s"],"all_finite":finite,"path_trace_max_abs_F_error":perr,"quality_pass":bool(finite and perr<1e-6 and msg["errors"]==0 and len(z["time"])-1>=int(.8*c["path"]["target_increments"])),"right_u1_min":float(u1.min()),"right_u1_max":float(u1.max()),"right_u1_end":float(u1[-1]),"S11_min_MPa":float(z["stress_mean"][:,0].min()),"S11_max_MPa":float(z["stress_mean"][:,0].max()),"Mises_max_MPa":float(z["mises_mean_ip"].max()),"max_abs_SDV_final":float(np.abs(z["sdv_ip"][-1]).max()),"builtin_PE_max_abs":float(np.abs(z["plastic_strain_ip"]).max()),"builtin_PEEQ_max":float(z["peeq_ip"].max()),"odb_size_bytes":(runroot/pid/(pid+".odb")).stat().st_size,"npz_size_bytes":(npzdir/(pid+".npz")).stat().st_size};row.update({"abaqus_"+k:v for k,v in msg.items()});rows.append(row)
   g=gt.create_group(pid)
   for k in z.files:
    if k=="region_names":continue
    g.create_dataset(k,data=np.asarray(z[k]),compression="gzip",compression_opts=4,shuffle=True)
   g.attrs["family"]=c["family"];g.attrs["orientation_id"]=c["orientation_id"];g.attrs["duration_s"]=c["path"]["duration_s"];g.attrs["path_json"]=json.dumps(c["path"]);g.attrs["quality_pass"]=row["quality_pass"]
   if idx%50==0:print("SUMMARY",split,idx,"/",len(cases),"elapsed",round(time.time()-t0,1),flush=True)
 df=pd.DataFrame(rows);df.to_csv(OUT/(split+"_index.csv"),index=False)
 fam=df.groupby("family").agg(n=("trajectory_id","count"),passed=("quality_pass","sum"),states_total=("accepted_states","sum"),states_mean=("accepted_states","mean"),states_min=("accepted_states","min"),states_max=("accepted_states","max"),cpu_total_s=("abaqus_total_cpu_time_s","sum"),cpu_mean_s=("abaqus_total_cpu_time_s","mean"),wall_mean_s=("abaqus_wallclock_time_s","mean"),cutbacks_total=("abaqus_cutbacks","sum"),global_iter_total=("abaqus_global_iterations","sum"),max_abs_F_error=("path_trace_max_abs_F_error","max"),errors_total=("abaqus_errors","sum")).reset_index();fam.to_csv(OUT/(split+"_family_summary.csv"),index=False)
 summary={"split":split,"n_trajectories":len(df),"quality_pass":int(df.quality_pass.sum()),"quality_fail":int((~df.quality_pass).sum()),"all_finite":bool(df.all_finite.all()),"max_path_trace_F_error":float(df.path_trace_max_abs_F_error.max()),"total_frames_including_initial":int(df.frames.sum()),"total_accepted_states":int(df.accepted_states.sum()),"states_per_trajectory_mean":float(df.accepted_states.mean()),"states_min":int(df.accepted_states.min()),"states_max":int(df.accepted_states.max()),"abaqus_total_cpu_s":float(df.abaqus_total_cpu_time_s.sum()),"abaqus_total_wallclock_s":float(df.abaqus_wallclock_time_s.sum()),"global_iterations":int(df.abaqus_global_iterations.sum()),"cutbacks":int(df.abaqus_cutbacks.sum()),"errors":int(df.abaqus_errors.sum()),"total_odb_bytes":int(df.odb_size_bytes.sum()),"total_npz_bytes":int(df.npz_size_bytes.sum()),"hdf5_bytes":h5path.stat().st_size,"builtin_PE_max":float(df.builtin_PE_max_abs.max()),"builtin_PEEQ_max":float(df.builtin_PEEQ_max.max()),"family_summary":fam.to_dict(orient="records")}
 (OUT/(split+"_summary.json")).write_text(json.dumps(summary,indent=2),encoding="utf-8");return summary
if __name__=="__main__":
 s1=summarize("validation");s2=summarize("calibration")
 fig,axs=plt.subplots(1,2,figsize=(11.5,4.3))
 for ax,split,s in [(axs[0],"validation",s1),(axs[1],"calibration",s2)]:
  d=pd.read_csv(OUT/(split+"_index.csv"));ax.hist(d.accepted_states,bins=30,color="#3676a8" if split=="validation" else "#70ad47",edgecolor="white");ax.set_xlabel("Accepted states per trajectory");ax.set_ylabel("Trajectory count");ax.set_title(f"{split}: {s['n_trajectories']} trajectories, {s['total_accepted_states']} states");ax.grid(alpha=.15)
 fig.suptitle("Formal validation and calibration splits v1",fontsize=13);fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(OUT/"val_cal_quality.png",dpi=240)
 print(json.dumps({"validation":{k:v for k,v in s1.items() if k!="family_summary"},"calibration":{k:v for k,v in s2.items() if k!="family_summary"}},indent=2))
