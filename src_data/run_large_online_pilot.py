"""Run precompiled v3 online GRU on aggressive-increment tension pilot."""
from __future__ import annotations
import concurrent.futures, json, os, shutil, subprocess, time
from pathlib import Path
ROOT=Path(r"D:\lunwen"); base=ROOT/"experiments"/"large_increment_v3"; out=ROOT/"results"/"large_increment_v3"/"online_pilot"; out.mkdir(parents=True,exist_ok=True)
lib=ROOT/"experiments"/"online_consistent_v3"/"compiled_online"; assets=ROOT/"experiments"/"online_consistent_v3"/"online_model"; wrapper=str(ROOT/"run_abaqus_with_compilers.cmd"); tmpbase=ROOT/"temp_large_online_pilot"; tmpbase.mkdir(exist_ok=True)
Ns=[10,20,30,40,60,80]; modes=["record","hybrid"]
def run(item):
 n,mode=item; wd=base/"online_pilot"/mode/f"T{n}"; wd.mkdir(parents=True,exist_ok=True); src=base/"pilot_inputs"/f"T{n}"/f"T{n}.inp"; dst=wd/src.name
 if not dst.exists():shutil.copy2(src,dst)
 (wd/"abaqus_v6.env").write_text(f'usub_lib_dir="{lib}"\n',encoding="ascii"); temp=tmpbase/f"{mode}_T{n}";temp.mkdir(exist_ok=True)
 env=os.environ.copy();env.update({"TEMP":str(temp),"TMP":str(temp),"TMPDIR":str(temp),"CP_ASSET_DIR":str(assets),"CP_PREDICT_MODE":mode,"CP_PREDICT_ALPHA":"1.0","CP_PREDICT_LOG":str(out/f"{mode}_T{n}.csv")})
 job=f"lg_{mode}_T{n}";log=out/f"{job}.console.log";t=time.time()
 with log.open("wb") as f:p=subprocess.run(["cmd.exe","/c",wrapper,f"job={job}",f"input=T{n}.inp","cpus=1","interactive"],cwd=str(wd),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
 sta=(wd/f"{job}.sta").read_text(errors="ignore") if (wd/f"{job}.sta").exists() else "";msg=(wd/f"{job}.msg").read_text(errors="ignore") if (wd/f"{job}.msg").exists() else ""
 return {"N":n,"mode":mode,"rc":p.returncode,"ok":"COMPLETED SUCCESSFULLY" in sta,"errors":msg.count("ERROR MESSAGES"),"wall":time.time()-t}
items=[(n,m) for m in modes for n in Ns];res=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for r in ex.map(run,items):res.append(r);print(r,flush=True)
(out/"pilot_results.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
