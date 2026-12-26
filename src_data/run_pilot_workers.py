from __future__ import annotations
import concurrent.futures, json, os, subprocess, time
from pathlib import Path

ROOT=Path(r"D:\lunwen")
manifest=json.loads((ROOT/"configs"/"pilot_manifest.json").read_text())
wrapper=str(ROOT/"run_abaqus_with_compilers.cmd")
logdir=ROOT/"results"/"week3"/"job_console"
logdir.mkdir(parents=True,exist_ok=True)
tempbase=ROOT/"temp_pilot"
tempbase.mkdir(exist_ok=True)

def completed(case):
    sta=Path(case["workdir"])/(case["job"]+".sta")
    if not sta.exists(): return False
    try: return "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta.read_text(errors="ignore")
    except Exception: return False

pending=[c for c in manifest["cases"] if not completed(c)]
print("PILOT_WORKERS pending",len(pending),"already_completed",len(manifest["cases"])-len(pending),flush=True)

def run(case):
    pid=case["id"]; wd=Path(case["workdir"]); temp=tempbase/pid; temp.mkdir(exist_ok=True)
    env=os.environ.copy(); env["TEMP"]=str(temp); env["TMP"]=str(temp)
    cmd=["cmd.exe","/c",wrapper,f"job={case['job']}",f"input={Path(case['input']).name}","user=OXFORD-UMAT.f","cpus=1","interactive"]
    t0=time.time(); log=logdir/(pid+".log")
    try:
        with log.open("wb") as f:
            p=subprocess.run(cmd,cwd=str(wd),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
        rc=p.returncode
    except Exception as e:
        rc=-999; log.write_text(str(e),encoding="utf-8")
    dt=time.time()-t0; ok=completed(case)
    return {"id":pid,"ok":ok,"returncode":rc,"launch_wall_s":round(dt,3)}

results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    fut={ex.submit(run,c):c for c in pending}
    for f in concurrent.futures.as_completed(fut):
        r=f.result(); results.append(r); print("PILOT_DONE",json.dumps(r),flush=True)
    (ROOT/"results"/"week3"/"worker_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
print("PILOT_ALL_FINISHED ok",sum(x["ok"] for x in results),"failed",sum(not x["ok"] for x in results),flush=True)
