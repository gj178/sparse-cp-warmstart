from __future__ import annotations
import concurrent.futures, json, os, subprocess, time
from pathlib import Path
ROOT=Path(r"D:\lunwen")
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
cases=[x for x in manifest if x["split"] in ("validation","calibration")]
WORKERS=8; wrapper=str(ROOT/"run_abaqus_with_compilers.cmd"); out=ROOT/"results"/"week6"
logs=out/"job_console"; logs.mkdir(parents=True,exist_ok=True); tempbase=ROOT/"temp_formal_val_cal"; tempbase.mkdir(exist_ok=True); runroot=ROOT/"abaqus"/"formal_v1"/"runs"
ENV_LINE='usub_lib_dir="D:\\\\lunwen\\\\abaqus\\\\compiled_oracle"\n'
def completed(c):
 p=runroot/c["trajectory_id"]/(c["trajectory_id"]+".sta")
 try:return p.exists() and "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in p.read_text(errors="ignore")
 except:return False
pending=[c for c in cases if not completed(c)]
print("FORMAL_VAL_CAL start pending",len(pending),"completed",len(cases)-len(pending),"workers",WORKERS,flush=True)
def run(case):
 pid=case["trajectory_id"]; wd=runroot/pid; temp=tempbase/pid; temp.mkdir(exist_ok=True); (wd/"abaqus_v6.env").write_text(ENV_LINE,encoding="ascii")
 inp=wd/(pid+".inp")
 if not inp.exists():return {"id":pid,"split":case["split"],"ok":False,"error":"input missing"}
 env=os.environ.copy();env["TEMP"]=str(temp);env["TMP"]=str(temp)
 cmd=["cmd.exe","/c",wrapper,f"job={pid}",f"input={pid}.inp","cpus=1","interactive"]; t=time.time(); log=logs/(pid+".log")
 try:
  with log.open("wb") as f:p=subprocess.run(cmd,cwd=str(wd),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=300)
  rc=p.returncode
 except Exception as e:rc=-999;log.write_text(str(e),encoding="utf-8")
 return {"id":pid,"split":case["split"],"ok":completed(case),"returncode":rc,"wall_s":round(time.time()-t,3)}
res=[];t0=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
 fut={ex.submit(run,c):c for c in pending}
 for f in concurrent.futures.as_completed(fut):
  r=f.result();res.append(r)
  if len(res)%10==0 or not r["ok"] or len(res)==len(pending):
   prog={"finished":len(res),"total":len(pending),"ok":sum(x["ok"] for x in res),"failed":sum(not x["ok"] for x in res),"elapsed_s":round(time.time()-t0,1)}
   (out/"val_cal_progress.json").write_text(json.dumps(prog,indent=2),encoding="utf-8");print("FORMAL_VAL_CAL progress",json.dumps(prog),flush=True)
   if not r["ok"]:print("FORMAL_VAL_CAL FAILURE",json.dumps(r),flush=True)
(out/"val_cal_worker_results.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
print("FORMAL_VAL_CAL finished ok",sum(x["ok"] for x in res),"failed",sum(not x["ok"] for x in res),flush=True)
