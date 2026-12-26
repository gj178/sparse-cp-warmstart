"""Precompiled record/hybrid runs for aggressive-increment independent cohort."""
from __future__ import annotations
import argparse,concurrent.futures,json,os,shutil,subprocess,time
from pathlib import Path
ROOT=Path(r"D:\lunwen"); base=ROOT/"experiments"/"large_increment_v3"; cfg=json.loads((ROOT/"configs"/"independent_online_v3_calibration.json").read_text()); wrapper=str(ROOT/"run_abaqus_with_compilers.cmd")
ap=argparse.ArgumentParser();ap.add_argument("--model-tag",default="v3seed24e300");ap.add_argument("--assets",default=str(ROOT/"experiments"/"online_consistent_v3"/"online_model"));ap.add_argument("--library",default=str(ROOT/"experiments"/"online_consistent_v3"/"compiled_online"));ap.add_argument("--Ns",nargs="+",type=int,default=[40,60]);ap.add_argument("--modes",nargs="+",default=["record","hybrid"]);ap.add_argument("--workers",type=int,default=8);ap.add_argument("--ids",nargs="*",help="optional trajectory ids; default is all 24 frozen trajectories");args=ap.parse_args()
out=ROOT/"results"/"large_increment_v3"/"cohort"/args.model_tag;out.mkdir(parents=True,exist_ok=True);lib=Path(args.library);tmpbase=ROOT/"temp_large_cohort_v3";tmpbase.mkdir(exist_ok=True)
def run(item):
 n,mode,rec=item;pid=rec["trajectory_id"];wd=base/"cohort_runs"/args.model_tag/f"N{n}"/mode/pid;wd.mkdir(parents=True,exist_ok=True);src=base/"cohort_inputs"/f"N{n}"/pid/f"{pid}.inp";dst=wd/f"{pid}.inp"
 if not dst.exists():shutil.copy2(src,dst)
 (wd/"abaqus_v6.env").write_text(f'usub_lib_dir="{lib}"\n',encoding="ascii");temp=tmpbase/f"{args.model_tag}_N{n}_{mode}_{pid}";temp.mkdir(exist_ok=True)
 env=os.environ.copy();env.update({"TEMP":str(temp),"TMP":str(temp),"TMPDIR":str(temp),"CP_ASSET_DIR":args.assets,"CP_PREDICT_MODE":mode,"CP_PREDICT_ALPHA":"1.0","CP_PREDICT_LOG":str(out/f"N{n}_{mode}_{pid}.csv")})
 job=f"lc_{mode}_N{n}_{pid[-4:]}";log=out/f"N{n}_{mode}_{pid}.console.log";t=time.time()
 try:
  with log.open("wb") as f:p=subprocess.run(["cmd.exe","/c",wrapper,f"job={job}",f"input={pid}.inp","cpus=1","interactive"],cwd=str(wd),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
  rc=p.returncode
 except Exception as e:rc=-999;log.write_text(str(e))
 sta=(wd/f"{job}.sta").read_text(errors="ignore") if (wd/f"{job}.sta").exists() else ""
 return {"N":n,"mode":mode,"id":pid,"family":rec["family"],"orientation":rec["orientation_id"],"rc":rc,"ok":"COMPLETED SUCCESSFULLY" in sta,"wall_s":round(time.time()-t,3)}
trajectories=[r for r in cfg["trajectories"] if not args.ids or r["trajectory_id"] in args.ids]
items=[(n,m,r) for m in args.modes for n in args.Ns for r in trajectories];res=[];t0=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
 for fut in concurrent.futures.as_completed([ex.submit(run,x) for x in items]):
  r=fut.result();res.append(r)
  if len(res)%8==0 or not r["ok"] or len(res)==len(items):
   prog={"finished":len(res),"total":len(items),"ok":sum(x["ok"] for x in res),"failed":sum(not x["ok"] for x in res),"elapsed_s":round(time.time()-t0,1)};(out/"progress.json").write_text(json.dumps(prog,indent=2));print("LARGE_COHORT",json.dumps(prog),flush=True)
(out/f"results_{'_'.join(args.modes)}.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
