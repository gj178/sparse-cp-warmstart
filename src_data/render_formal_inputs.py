from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path

ROOT=Path(r"D:\lunwen")
sys.path.insert(0,str(ROOT/"src_data"))
import generate_pilot as gp

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ids",nargs="*",default=[])
    ap.add_argument("--split",default=None)
    ap.add_argument("--all",action="store_true")
    ap.add_argument("--output-root",default=str(ROOT/"abaqus"/"formal_v1"/"runs"))
    ap.add_argument("--skip-sources",action="store_true")
    args=ap.parse_args()
    data=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
    if args.ids: chosen=[x for x in data if x["trajectory_id"] in set(args.ids)]
    elif args.split: chosen=[x for x in data if x["split"]==args.split]
    elif args.all: chosen=data
    else: ap.error("select --ids, --split, or --all")
    if args.ids and len(chosen)!=len(set(args.ids)): raise SystemExit("unknown trajectory id")
    outroot=Path(args.output_root); outroot.mkdir(parents=True,exist_ok=True)
    source_dir=ROOT/"abaqus"/"baseline_7grain"
    rendered=[]
    forced_max=[None]
    def formal_step(duration,max_inc=None):
        if forced_max[0] is None: raise RuntimeError("max increment not set")
        initial=duration/200.0; maximum=forced_max[0]; minimum=duration*1e-8
        return ("*Step, name=LOADING, nlgeom=YES, inc=10000\n*Static\n"+
                f"{initial:.12g}, {duration:.12g}, {minimum:.12g}, {maximum:.12g}\n**\n")
    gp.step_block=formal_step
    for x in chosen:
        pid=x["trajectory_id"]; wd=outroot/pid; wd.mkdir(parents=True,exist_ok=True)
        if (not args.skip_sources) and (not (wd/"OXFORD-UMAT.f").exists()):
            for src in source_dir.glob("*.f"): shutil.copy2(src,wd/src.name)
        oid=x["orientation_id"]; gp.ORIENT[oid]=tuple(x["euler_deg"])
        p=x["path"]; forced_max[0]=p["max_increment_s"]
        if p["type"]=="uniaxial":
            text=gp.uniaxial_input(pid,x["family"],oid,p["duration_s"],p["fraction"],p["ux_right"])
        elif p["type"]=="simple_shear":
            text=gp.simple_shear_input(pid,x["family"],oid,p["duration_s"],p["gamma"][-1])
        elif p["type"]=="affine_nonprop":
            text=gp.affine_nonprop_input(pid,x["family"],oid,p["duration_s"],p["lambda_x"],p["gamma"])
        else: raise KeyError(p["type"])
        inp=wd/(pid+".inp"); inp.write_text(text,encoding="ascii")
        rendered.append({"trajectory_id":pid,"split":x["split"],"family":x["family"],"orientation_id":oid,"input":str(inp),"workdir":str(wd)})
    summary={"rendered":len(rendered),"entries":rendered}
    if args.ids:
        (ROOT/"results"/"week4"/"formal_renderer_dryrun.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({"rendered":len(rendered),"output_root":str(outroot)},indent=2))

if __name__=="__main__":
    main()

