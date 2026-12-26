from __future__ import annotations
import csv, json, math, re
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(r"D:\lunwen")
MAN=ROOT/"configs"/"pilot_manifest.json"
TRAJ=ROOT/"data_raw"/"pilot_v0"/"trajectories"
META=ROOT/"results"/"week3"/"trajectory_meta"
OUT=ROOT/"results"/"week3"

def msg_summary(path):
    t=Path(path).read_text(errors="ignore")
    patterns={
      "increments":r"TOTAL OF\s+(\d+)\s+INCREMENTS","cutbacks":r"(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION",
      "global_iterations":r"(\d+)\s+ITERATIONS INCLUDING CONTACT","analysis_warnings":r"(\d+)\s+WARNING MESSAGES DURING ANALYSIS",
      "errors":r"(\d+)\s+ERROR MESSAGES","total_cpu_time_s":r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.Ee+-]+)",
      "wallclock_time_s":r"WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.Ee+-]+)","memory_peak_reported_gb":r"MEMORY PEAK \(GB\)\s*=\s*([0-9.Ee+-]+)"}
    out={}
    for k,p in patterns.items():
        m=re.search(p,t)
        out[k]=float(m.group(1)) if m else None
    return out

def deformation_from_nodes(names,U):
    lab={}
    for i,n in enumerate(names):
        s=n.decode() if isinstance(n,bytes) else str(n)
        lab[int(s.rsplit(".",1)[1])]=i
    pairs={0:[(2,1),(3,4),(6,5),(7,8)],1:[(4,1),(3,2),(8,5),(7,6)],2:[(5,1),(6,2),(8,4),(7,3)]}
    F=np.tile(np.eye(3,dtype=float),(len(U),1,1))
    for j in range(3):
        for hi,lo in pairs[j]:
            F[:,:,j]+=(U[:,lab[hi],:]-U[:,lab[lo],:])/float(len(pairs[j]))
    return F,lab

def main():
    man=json.loads(MAN.read_text())["cases"]
    rows=[]; details={}; h5path=ROOT/"data_raw"/"pilot_v0"/"pilot_dataset_v0.h5"
    with h5py.File(h5path,"w") as h5:
        h5.attrs["pilot_version"]="v0"; h5.attrs["created_by"]="summarize_pilot.py"
        gt=h5.create_group("trajectories")
        for c in man:
            pid=c["id"]; z=np.load(TRAJ/(pid+".npz")); names=z["region_names"]
            F,lab=deformation_from_nodes(names,z["U_node"])
            right=[lab[i] for i in [2,3,6,7]]
            right_u=z["U_node"][:,right,:]
            right_u1=right_u[:,:,0].mean(axis=1)
            msg=msg_summary(Path(c["workdir"])/(c["job"]+".msg"))
            meta=json.loads((META/(pid+".json")).read_text())
            arrays={k:z[k] for k in z.files if k!="region_names"}
            finite=bool(all(np.isfinite(a).all() for a in arrays.values()))
            # Expected terminal F for the generator definition.
            path=c["path"]
            if path["type"]=="uniaxial":
                expected=np.diag([1.0+path["ux_right"][-1],1.0,1.0])
            elif path["type"]=="simple_shear":
                expected=np.array([[1.0,path["gamma_end"],0.0],[0,1,0],[0,0,1]])
            else:
                lx=path["lambda_x"][-1]; g=path["gamma"][-1]; ly=lx**-0.5
                expected=np.array([[lx,g,0.0],[0,ly,0.0],[0,0,ly]])
            Fend=F[-1]
            if path["type"]=="uniaxial":
                ferr=float(abs(Fend[0,0]-expected[0,0]))
            else:
                ferr=float(np.max(np.abs(Fend-expected)))
            # Reversal count from the controlled right-face U1.
            state=0; reversals=0
            for v in right_u1:
                ns=1 if v>1e-8 else (-1 if v<-1e-8 else 0)
                if ns!=0:
                    if state!=0 and ns!=state: reversals+=1
                    state=ns
            row={
              "id":pid,"family":c["family"],"orientation":c["orientation"],"duration_s":c["duration_s"],"path_type":path["type"],
              "control":c["control"],"frames":len(z["time"]),"accepted_states":len(z["time"])-1,"time_last":float(z["time"][-1]),
              "all_finite":finite,"path_terminal_F_max_abs_error":ferr,"unexpected_sign_reversals":reversals,
              "right_u1_first":float(right_u1[0]),"right_u1_min":float(right_u1.min()),"right_u1_max":float(right_u1.max()),"right_u1_end":float(right_u1[-1]),
              "final_F11":float(Fend[0,0]),"final_F12":float(Fend[0,1]),"final_F21":float(Fend[1,0]),
              "S11_min_MPa":float(z["stress_mean"][:,0].min()),"S11_max_MPa":float(z["stress_mean"][:,0].max()),
              "S11_end_MPa":float(z["stress_mean"][-1,0]),"S12_min_MPa":float(z["stress_mean"][:,3].min()),"S12_max_MPa":float(z["stress_mean"][:,3].max()),
              "Mises_max_MPa":float(z["mises_mean_ip"].max()),"max_abs_SDV_final":float(np.abs(z["sdv_ip"][-1]).max()),"mean_abs_SDV_final":float(np.abs(z["sdv_ip"][-1]).mean()),
              "builtin_PE_max_abs":float(np.abs(z["plastic_strain_ip"]).max()),"builtin_PEEQ_max":float(z["peeq_ip"].max()),
              "odb_size_bytes":(Path(c["workdir"])/(c["job"]+".odb")).stat().st_size,"npz_size_bytes":(TRAJ/(pid+".npz")).stat().st_size,
            }
            for k,v in msg.items(): row["abaqus_"+k]=v
            rows.append(row); details[pid]={"manifest":c,"summary":row,"meta":meta}
            g=gt.create_group(pid)
            for k,a in arrays.items():
                arr=np.asarray(a); g.create_dataset(k,data=arr,compression="gzip",compression_opts=4,shuffle=True)
            g.attrs["family"]=c["family"]; g.attrs["orientation"]=c["orientation"]; g.attrs["duration_s"]=c["duration_s"]; g.attrs["path_json"]=json.dumps(path)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"pilot_timing.csv",index=False)
    (OUT/"pilot_dataset_details.json").write_text(json.dumps(details,indent=2,ensure_ascii=False),encoding="utf-8")
    # Family aggregate.
    agg=df.groupby("family").agg(n=("id","count"),increments_mean=("accepted_states","mean"),increments_min=("accepted_states","min"),increments_max=("accepted_states","max"),cpu_mean_s=("abaqus_total_cpu_time_s","mean"),cpu_max_s=("abaqus_total_cpu_time_s","max"),wall_mean_s=("abaqus_wallclock_time_s","mean"),wall_max_s=("abaqus_wallclock_time_s","max"),cutbacks_total=("abaqus_cutbacks","sum"),global_iterations_total=("abaqus_global_iterations","sum"),errors_total=("abaqus_errors","sum")).reset_index()
    agg.to_csv(OUT/"pilot_family_summary.csv",index=False)
    summary={
      "n_trajectories":len(df),"n_success_in_sta":int(sum((Path(c["workdir"])/(c["job"]+".sta")).read_text(errors="ignore").count("THE ANALYSIS HAS COMPLETED SUCCESSFULLY")>0 for c in man)),
      "all_finite":bool(df.all_finite.all()),"max_path_terminal_F_error":float(df.path_terminal_F_max_abs_error.max()),
      "total_accepted_states":int(df.accepted_states.sum()),"frames_including_initial":int(df.frames.sum()),
      "total_odb_bytes":int(df.odb_size_bytes.sum()),"total_npz_bytes":int(df.npz_size_bytes.sum()),"hdf5_size_bytes":h5path.stat().st_size,
      "abaqus_reported_cpu_total_s":float(df.abaqus_total_cpu_time_s.sum()),"abaqus_reported_wall_total_s":float(df.abaqus_wallclock_time_s.sum()),
      "mean_cpu_per_trajectory_s":float(df.abaqus_total_cpu_time_s.mean()),"max_cpu_per_trajectory_s":float(df.abaqus_total_cpu_time_s.max()),
      "mean_wall_per_trajectory_s":float(df.abaqus_wallclock_time_s.mean()),"max_wall_per_trajectory_s":float(df.abaqus_wallclock_time_s.max()),
      "total_cutbacks":int(df.abaqus_cutbacks.sum()),"total_global_iterations":int(df.abaqus_global_iterations.sum()),"total_errors":int(df.abaqus_errors.sum()),
      "builtin_PE_max":float(df.builtin_PE_max_abs.max()),"builtin_PEEQ_max":float(df.builtin_PEEQ_max.max()),
      "family_summary":agg.to_dict(orient="records")}
    (OUT/"pilot_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    # Four-panel physical validation figure.
    fig,axs=plt.subplots(2,2,figsize=(11.8,8.2))
    ax=axs[0,0]
    for pid,label in [("p01_M_tension_O000","O000"),("p02_M_tension_O045","O045"),("p03_M_tension_O111","O111"),("p04_M_tension_R1","R1"),("p05_M_tension_R2","R2"),("p06_M_tension_R3","R3")]:
        z=np.load(TRAJ/(pid+".npz")); ax.plot(z["log_strain_ip"][:,0,0]*100,z["stress_mean"][:,0],marker="o",ms=2.5,lw=1.3,label=label)
    ax.set_xlabel("LE11 at IP1 (%)"); ax.set_ylabel("Mean S11 (MPa)"); ax.set_title("Monotonic tension orientations"); ax.grid(alpha=.2); ax.legend(frameon=False,ncol=2,fontsize=8)
    ax=axs[0,1]; z=np.load(TRAJ/"p10_C_symmetric_O000.npz"); names=z["region_names"]; F,lab=deformation_from_nodes(names,z["U_node"]); right=[lab[i] for i in [2,3,6,7]]; u=z["U_node"][:,right,0].mean(axis=1); ax.plot(u*100,z["stress_mean"][:,0],marker="o",ms=2.5,lw=1.4,label="S11"); ax.plot(u*100,z["stress_mean"][:,3],lw=1,label="S12"); ax.set_xlabel("Right-face mean U1 (displacement, %) "); ax.set_ylabel("Stress (MPa)"); ax.set_title("p10: symmetric reversed cycle"); ax.grid(alpha=.2); ax.legend(frameon=False)
    ax=axs[1,0]; z=np.load(TRAJ/"p16_B_variable_O000.npz"); names=z["region_names"]; F,lab=deformation_from_nodes(names,z["U_node"]); right=[lab[i] for i in [2,3,6,7]]; u=z["U_node"][:,right,0].mean(axis=1); ax.plot(z["time"],u,label="U1 right face",color="#d97706"); ax.plot(z["time"],z["stress_mean"][:,0]/1000.0,label="S11 / 1000",color="#1f4e79"); ax.set_xlabel("Step time (s)"); ax.set_ylabel("Displacement / GPa-scaled stress"); ax.set_title("p16: asymmetric variable-amplitude blocks"); ax.grid(alpha=.2); ax.legend(frameon=False)
    ax=axs[1,1]; z=np.load(TRAJ/"p25_N_nonprop_O000.npz"); ax.plot(z["time"],z["stress_mean"][:,0],label="S11"); ax.plot(z["time"],z["stress_mean"][:,3],label="S12"); ax.plot(z["time"],z["stress_mean"][:,4],label="S13"); ax.plot(z["time"],z["stress_mean"][:,5],label="S23"); ax.set_xlabel("Step time (s)"); ax.set_ylabel("Mean stress component (MPa)"); ax.set_title("p25: non-proportional axial-shear affine path"); ax.grid(alpha=.2); ax.legend(frameon=False,ncol=2)
    fig.suptitle("Third-week pilot: physical paths and history diversity",fontsize=13); fig.tight_layout(rect=[0,0,1,.97]); fig.savefig(OUT/"pilot_path_examples.png",dpi=280); fig.savefig(OUT/"pilot_path_examples.pdf")
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()



