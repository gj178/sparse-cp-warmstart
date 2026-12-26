from __future__ import annotations
import concurrent.futures, json, os, subprocess, time
from pathlib import Path

ROOT=Path(r"D:\lunwen")
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
train=[x for x in manifest if x["split"]=="train"]
WORKERS=8
wrapper=str(ROOT/"run_abaqus_with_compilers.cmd")
out=ROOT/"results"/"week5"
logs=out/"train_job_console"; logs.mkdir(parents=True,exist_ok=True)
tempbase=ROOT/"temp_formal_train"; tempbase.mkdir(exist_ok=True)
runroot=ROOT/"abaqus"/"formal_v1"/"runs"
ENV_LINE='usub_lib_dir="D:\\\\lunwen\\\\abaqus\\\\compiled_oracle"\n'

def completed(case):
    sta=runroot/case["trajectory_id"]/(case["trajectory_id"]+".sta")
    if not sta.exists(): return False
    try: return "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta.read_text(errors="ignore")
    except Exception: return False

pending=[c for c in train if not completed(c)]
print("FORMAL_TRAIN start pending",len(pending),"completed",len(train)-len(pending),"workers",WORKERS,flush=True)

def run(case):
    pid=case["trajectory_id"]; wd=runroot/pid; temp=tempbase/pid; temp.mkdir(exist_ok=True)
    (wd/"abaqus_v6.env").write_text(ENV_LINE,encoding="ascii")
    inp=wd/(pid+".inp")
    if not inp.exists(): return {"id":pid,"ok":False,"error":"input missing"}
    env=os.environ.copy(); env["TEMP"]=str(temp); env["TMP"]=str(temp)
    cmd=["cmd.exe","/c",wrapper,f"job={pid}",f"input={pid}.inp","cpus=1","interactive"]
    t0=time.time(); log=logs/(pid+".log")
    try:
        with log.open("wb") as f:
            p=subprocess.run(cmd,cwd=str(wd),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=300)
        rc=p.returncode
    except Exception as e:
        rc=-999; log.write_text(str(e),encoding="utf-8")
    dt=time.time()-t0; ok=completed(case)
    return {"id":pid,"ok":ok,"returncode":rc,"wall_s":round(dt,3)}

results=[]; t0=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    fut={ex.submit(run,c):c for c in pending}
    for f in concurrent.futures.as_completed(fut):
        r=f.result(); results.append(r)
        if (len(results)%10==0) or (not r["ok"]) or len(results)==len(pending):
            prog={"finished":len(results),"total":len(pending),"ok":sum(x["ok"] for x in results),"failed":sum(not x["ok"] for x in results),"elapsed_s":round(time.time()-t0,1)}
            (out/"train_progress.json").write_text(json.dumps(prog,indent=2),encoding="utf-8")
            print("FORMAL_TRAIN progress",json.dumps(prog),flush=True)
            if not r["ok"]: print("FORMAL_TRAIN FAILURE",json.dumps(r),flush=True)
(out/"train_worker_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
print("FORMAL_TRAIN finished ok",sum(x["ok"] for x in results),"failed",sum(not x["ok"] for x in results),flush=True)
