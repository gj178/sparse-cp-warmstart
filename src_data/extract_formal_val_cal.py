from __future__ import annotations
import concurrent.futures, json, subprocess, time
from pathlib import Path
ROOT=Path(r"D:\lunwen")
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
cases=[x for x in manifest if x["split"] in ("validation","calibration")]
OUT=ROOT/"results"/"week6"; LOGS=OUT/"extraction_logs"; LOGS.mkdir(parents=True,exist_ok=True)
script=str(ROOT/"src_data"/"extract_pilot_single.py"); abaqus=r"D:\SIMULIA\Commands\abaqus.bat"
def run(case):
 split=case["split"]; pid=case["trajectory_id"]; npzdir=ROOT/"data_raw"/"formal_v1"/split/"npz"; npzdir.mkdir(parents=True,exist_ok=True)
 metadir=OUT/(split+"_meta"); metadir.mkdir(parents=True,exist_ok=True)
 odb=ROOT/"abaqus"/"formal_v1"/"runs"/pid/(pid+".odb"); npz=npzdir/(pid+".npz"); meta=metadir/(pid+".json"); log=LOGS/(pid+".log")
 if npz.exists() and meta.exists() and npz.stat().st_size>1000:return {"id":pid,"split":split,"ok":True,"reused":True}
 cmd=["cmd.exe","/c",abaqus,"python",script,"--odb",str(odb),"--out-npz",str(npz),"--out-json",str(meta)]
 t=time.time()
 with log.open("wb") as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=180)
 return {"id":pid,"split":split,"ok":p.returncode==0 and npz.exists() and meta.exists(),"returncode":p.returncode,"wall_s":round(time.time()-t,3),"reused":False}
res=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
 for f in concurrent.futures.as_completed([ex.submit(run,c) for c in cases]):
  r=f.result();res.append(r)
  if len(res)%50==0 or not r["ok"] or len(res)==len(cases):print("VAL_CAL_EXTRACT",json.dumps({"finished":len(res),"total":len(cases),"ok":sum(x["ok"] for x in res),"failed":sum(not x["ok"] for x in res)}),flush=True)
(OUT/"val_cal_extraction_results.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
