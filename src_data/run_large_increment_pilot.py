"""Run precompiled original Oxford UMAT on aggressive increment pilot inputs."""
from __future__ import annotations
import concurrent.futures, json, os, subprocess, time
from pathlib import Path
ROOT=Path(r"D:\lunwen"); base=ROOT/"experiments"/"large_increment_v3"; out=ROOT/"results"/"large_increment_v3"/"pilot"; out.mkdir(parents=True,exist_ok=True)
lib=ROOT/"experiments"/"online_consistent_v3"/"compiled_online"; wrapper=str(ROOT/"run_abaqus_with_compilers.cmd"); tmpbase=ROOT/"temp_large_increment_v3"; tmpbase.mkdir(exist_ok=True)
def run(n):
 d=base/"pilot_inputs"/f"T{n}"; tmp=tmpbase/f"pilot_T{n}"; tmp.mkdir(exist_ok=True); (d/"abaqus_v6.env").write_text(f'usub_lib_dir="{lib}"\n',encoding="ascii")
 env=os.environ.copy();env.update({"TEMP":str(tmp),"TMP":str(tmp),"TMPDIR":str(tmp),"CP_PREDICT_MODE":"off"});log=out/f"P{n}.console.log";t=time.time()
 with log.open("wb") as f:p=subprocess.run(["cmd.exe","/c",wrapper,f"job=P{n}",f"input=T{n}.inp","cpus=1","interactive"],cwd=str(d),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
 sta=(d/f"P{n}.sta").read_text(errors="ignore") if (d/f"P{n}.sta").exists() else ""; msg=(d/f"P{n}.msg").read_text(errors="ignore") if (d/f"P{n}.msg").exists() else ""
 return {"N":n,"rc":p.returncode,"ok":"COMPLETED SUCCESSFULLY" in sta,"wall":time.time()-t,"cutbacks":msg.count("CUTBACKS IN AUTOMATIC INCREMENTATION")}
res=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for r in ex.map(run,[10,20,30,40,60,80]): res.append(r); print(r,flush=True)
(out/"pilot_results.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
