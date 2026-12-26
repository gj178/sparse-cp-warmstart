from __future__ import annotations
import concurrent.futures, json, subprocess, time
from pathlib import Path

ROOT=Path(r"D:\lunwen")
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
train=[x for x in manifest if x["split"]=="train"]
NPZ=ROOT/"data_raw"/"formal_v1"/"train"/"npz"; NPZ.mkdir(parents=True,exist_ok=True)
META=ROOT/"results"/"week5"/"train_meta"; META.mkdir(parents=True,exist_ok=True)
LOGS=ROOT/"results"/"week5"/"train_extraction_logs"; LOGS.mkdir(parents=True,exist_ok=True)
script=str(ROOT/"src_data"/"extract_pilot_single.py")
abaqus=r"D:\SIMULIA\Commands\abaqus.bat"

def run(case):
    pid=case["trajectory_id"]
    odb=ROOT/"abaqus"/"formal_v1"/"runs"/pid/(pid+".odb")
    npz=NPZ/(pid+".npz"); meta=META/(pid+".json"); log=LOGS/(pid+".log")
    if npz.exists() and meta.exists() and npz.stat().st_size>1000 and meta.stat().st_size>100:
        return {"id":pid,"ok":True,"reused":True}
    cmd=["cmd.exe","/c",abaqus,"python",script,"--odb",str(odb),"--out-npz",str(npz),"--out-json",str(meta)]
    t0=time.time()
    with log.open("wb") as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    ok=p.returncode==0 and npz.exists() and meta.exists()
    return {"id":pid,"ok":ok,"returncode":p.returncode,"wall_s":round(time.time()-t0,3),"reused":False}

results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    fut={ex.submit(run,c):c for c in train}
    for f in concurrent.futures.as_completed(fut):
        r=f.result(); results.append(r)
        if len(results)%50==0 or not r["ok"] or len(results)==len(train):
            prog={"finished":len(results),"total":len(train),"ok":sum(x["ok"] for x in results),"failed":sum(not x["ok"] for x in results)}
            print("FORMAL_EXTRACT",json.dumps(prog),flush=True)
(ROOT/"results"/"week5"/"train_extraction_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
