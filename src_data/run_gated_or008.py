"""Run compiled cheap-cosine gated v3 model on six OR008 trajectories."""
from __future__ import annotations
import concurrent.futures,json,os,shutil,subprocess,time
from pathlib import Path
ROOT=Path(r"D:\lunwen");base=ROOT/"experiments"/"online_consistent_v3";out=ROOT/"results"/"gated_online_v3";out.mkdir(parents=True,exist_ok=True);lib=base/"compiled_gated";assets=base/"online_model";wrapper=str(ROOT/"run_abaqus_with_compilers.cmd");tmpbase=ROOT/"temp_gated_online_v3";tmpbase.mkdir(exist_ok=True)
ids=["FV1_0641","FV1_0671","FV1_0695","FV1_0727","FV1_0759","FV1_0783"]
def run(pid):
 wd=base/"gated_runs2"/pid;wd.mkdir(parents=True,exist_ok=True);src=base/"online_model"/f"{pid}.inp";dst=wd/f"{pid}.inp"
 if not dst.exists():shutil.copy2(src,dst)
 (wd/"abaqus_v6.env").write_text(f'usub_lib_dir="{lib}"\n',encoding="ascii");tmp=tmpbase/("g2_"+pid);tmp.mkdir(exist_ok=True);env=os.environ.copy();env.update({"TEMP":str(tmp),"TMP":str(tmp),"TMPDIR":str(tmp),"CP_ASSET_DIR":str(assets),"CP_PREDICT_MODE":"hybrid","CP_PREDICT_LOG":str(out/f"gated2_{pid}.csv")});job=f"gated2_{pid[-4:]}";log=out/f"gated2_{pid}.console.log";t=time.time()
 with log.open("wb") as f:p=subprocess.run(["cmd.exe","/c",wrapper,f"job={job}",f"input={pid}.inp","cpus=1","interactive"],cwd=str(wd),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=300)
 sta=(wd/f"{job}.sta").read_text(errors="ignore") if (wd/f"{job}.sta").exists() else "";return {"id":pid,"rc":p.returncode,"ok":"COMPLETED SUCCESSFULLY" in sta,"wall_s":round(time.time()-t,3)}
res=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for r in ex.map(run,ids):res.append(r);print(r,flush=True)
(out/"run_results.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
