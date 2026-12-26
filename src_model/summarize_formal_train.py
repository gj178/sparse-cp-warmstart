from __future__ import annotations
import json, sys, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(r"D:\lunwen")
sys.path.insert(0,str(ROOT/"src_model"))
from summarize_pilot import deformation_from_nodes, msg_summary

OUT=ROOT/"results"/"week5"
TRAINNPZ=ROOT/"data_raw"/"formal_v1"/"train"/"npz"
META=OUT/"train_meta"
H5PATH=ROOT/"data_raw"/"formal_v1"/"train"/"training_dataset_v1.h5"
runroot=ROOT/"abaqus"/"formal_v1"/"runs"

def expected_trace(path,t):
    dur=path["duration_s"]; fractions=np.asarray(path["fraction"],float)*dur
    if path["type"]=="uniaxial":
        return None, np.interp(t,fractions,np.asarray(path["ux_right"],float))
    if path["type"]=="simple_shear":
        return None,np.interp(t,fractions,np.asarray(path["gamma"],float))
    if path["type"]=="affine_nonprop":
        lam=np.interp(t,fractions,np.asarray(path["lambda_x"],float))
        gam=np.interp(t,fractions,np.asarray(path["gamma"],float))
        return lam,gam
    raise KeyError(path["type"])

def path_error(F,time,path):
    lam,gam=expected_trace(path,time); err=0.0
    if path["type"]=="uniaxial":
        err=float(np.max(np.abs(F[:,0,0]-(1.0+gam))))
    elif path["type"]=="simple_shear":
        E=np.tile(np.eye(3),(len(time),1,1)); E[:,0,1]=gam
        err=float(np.max(np.abs(F-E)))
    else:
        ly=lam**-0.5; E=np.tile(np.eye(3),(len(time),1,1))
        E[:,0,0]=lam; E[:,0,1]=gam; E[:,1,1]=ly; E[:,2,2]=ly
        err=float(np.max(np.abs(F-E)))
    return err

def main():
    manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
    train=[x for x in manifest if x["split"]=="train"]
    rows=[]; t0=time.time()
    with h5py.File(H5PATH,"w") as h5:
        h5.attrs["dataset_version"]="formal_v1.0"; h5.attrs["split"]="train"; h5.attrs["planned_trajectories"]=640
        gt=h5.create_group("trajectories")
        for idx,c in enumerate(train,1):
            pid=c["trajectory_id"]; z=np.load(TRAINNPZ/(pid+".npz")); names=z["region_names"]
            F,lab=deformation_from_nodes(names,z["U_node"])
            msg=msg_summary(runroot/pid/(pid+".msg")); meta=json.loads((META/(pid+".json")).read_text())
            finite=bool(all(np.isfinite(z[k]).all() for k in z.files if k!="region_names"))
            perr=path_error(F,z["time"],c["path"]); dur=c["path"]["duration_s"]
            right=[lab[i] for i in [2,3,6,7]]; u1=z["U_node"][:,right,0].mean(axis=1)
            row={"trajectory_id":pid,"family":c["family"],"orientation_id":c["orientation_id"],"orientation_pool":c["orientation_pool"],
                 "frames":len(z["time"]),"accepted_states":len(z["time"])-1,"target_increments":c["path"]["target_increments"],
                 "duration_s":dur,"all_finite":finite,"path_trace_max_abs_F_error":perr,
                 "quality_pass":bool(finite and perr<1e-6 and msg["errors"]==0 and len(z["time"])-1>=int(.8*c["path"]["target_increments"])),
                 "right_u1_min":float(u1.min()),"right_u1_max":float(u1.max()),"right_u1_end":float(u1[-1]),
                 "S11_min_MPa":float(z["stress_mean"][:,0].min()),"S11_max_MPa":float(z["stress_mean"][:,0].max()),
                 "Mises_max_MPa":float(z["mises_mean_ip"].max()),"max_abs_SDV_final":float(np.abs(z["sdv_ip"][-1]).max()),
                 "builtin_PE_max_abs":float(np.abs(z["plastic_strain_ip"]).max()),"builtin_PEEQ_max":float(z["peeq_ip"].max()),
                 "odb_size_bytes":(runroot/pid/(pid+".odb")).stat().st_size,"npz_size_bytes":(TRAINNPZ/(pid+".npz")).stat().st_size}
            row.update({"abaqus_"+k:v for k,v in msg.items()}); rows.append(row)
            g=gt.create_group(pid)
            for k in z.files:
                if k=="region_names": continue
                a=np.asarray(z[k]); g.create_dataset(k,data=a,compression="gzip",compression_opts=4,shuffle=True)
            g.attrs["family"]=c["family"]; g.attrs["orientation_id"]=c["orientation_id"]; g.attrs["duration_s"]=dur; g.attrs["path_json"]=json.dumps(c["path"]); g.attrs["quality_pass"]=row["quality_pass"]
            if idx%100==0: print("SUMMARIZE_PROGRESS",idx,"/640 elapsed",round(time.time()-t0,1),flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/"formal_train_index.csv",index=False)
    fam=df.groupby("family").agg(n=("trajectory_id","count"),passed=("quality_pass","sum"),states_total=("accepted_states","sum"),states_mean=("accepted_states","mean"),states_min=("accepted_states","min"),states_max=("accepted_states","max"),cpu_total_s=("abaqus_total_cpu_time_s","sum"),cpu_mean_s=("abaqus_total_cpu_time_s","mean"),wall_mean_s=("abaqus_wallclock_time_s","mean"),cutbacks_total=("abaqus_cutbacks","sum"),global_iter_total=("abaqus_global_iterations","sum"),max_abs_F_error=("path_trace_max_abs_F_error","max"),errors_total=("abaqus_errors","sum")).reset_index(); fam.to_csv(OUT/"formal_train_family_summary.csv",index=False)
    summary={"n_trajectories":len(df),"quality_pass":int(df.quality_pass.sum()),"quality_fail":int((~df.quality_pass).sum()),"all_finite":bool(df.all_finite.all()),"max_path_trace_F_error":float(df.path_trace_max_abs_F_error.max()),"total_frames_including_initial":int(df.frames.sum()),"total_accepted_states":int(df.accepted_states.sum()),"states_per_trajectory_mean":float(df.accepted_states.mean()),"states_per_trajectory_min":int(df.accepted_states.min()),"states_per_trajectory_max":int(df.accepted_states.max()),"abaqus_total_cpu_s":float(df.abaqus_total_cpu_time_s.sum()),"abaqus_total_wallclock_s":float(df.abaqus_wallclock_time_s.sum()),"abaqus_total_global_iterations":int(df.abaqus_global_iterations.sum()),"abaqus_total_cutbacks":int(df.abaqus_cutbacks.sum()),"abaqus_total_errors":int(df.abaqus_errors.sum()),"total_odb_bytes":int(df.odb_size_bytes.sum()),"total_npz_bytes":int(df.npz_size_bytes.sum()),"hdf5_bytes":H5PATH.stat().st_size,"builtin_PE_max":float(df.builtin_PE_max_abs.max()),"builtin_PEEQ_max":float(df.builtin_PEEQ_max.max()),"family_summary":fam.to_dict(orient="records")}
    (OUT/"formal_train_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # Quality/cost overview.
    fig,axs=plt.subplots(2,2,figsize=(11.6,7.8))
    ax=axs[0,0]; ax.hist(df.accepted_states,bins=30,color="#3676a8",edgecolor="white"); ax.set_xlabel("Accepted states per trajectory"); ax.set_ylabel("Trajectory count"); ax.set_title("Actual sampling density"); ax.grid(alpha=.15)
    ax=axs[0,1]; famorder=fam.family.tolist(); ax.bar(famorder,fam.states_total/1000,color="#5b9bd5"); ax.tick_params(axis="x",rotation=35); ax.set_ylabel("Accepted states (thousands)"); ax.set_title("Accepted states by seen family"); ax.grid(axis="y",alpha=.2)
    ax=axs[1,0]; ax.scatter(df.abaqus_total_cpu_time_s,df.accepted_states,s=10,alpha=.45,color="#d97706"); ax.set_xlabel("Abaqus reported CPU time (s)"); ax.set_ylabel("Accepted states"); ax.set_title("Pure solve cost vs density"); ax.grid(alpha=.2)
    ax=axs[1,1]; ax.hist(df.abaqus_cutbacks,bins=np.arange(-.5,df.abaqus_cutbacks.max()+1.5,1),color="#70ad47",edgecolor="white"); ax.set_xlabel("Automatic cutbacks per trajectory"); ax.set_ylabel("Trajectory count"); ax.set_title("Convergence/retry behavior"); ax.grid(axis="y",alpha=.15)
    fig.suptitle("Formal training split v1: 640 accepted CPFE trajectories",fontsize=13); fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(OUT/"formal_train_quality.png",dpi=240)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()

