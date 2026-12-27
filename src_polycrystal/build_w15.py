"""Manifest for W15 calibration-only multipath Newton diagnostic."""
from __future__ import annotations
import hashlib,json
from pathlib import Path


def sha(p:Path)->str:
    d=hashlib.sha256()
    with p.open("rb") as h:
        for b in iter(lambda:h.read(1024*1024),b""): d.update(b)
    return d.hexdigest()


def main()->None:
    root=Path(__file__).resolve().parents[1]; w=root/"results/polycrystal_w15"
    paths=[root/p for p in ["src_polycrystal/w15_multipath_newton.py","src_polycrystal/build_w15.py","tests/test_polycrystal_w15.py","docs/polycrystal_w15/w15_calibration_newton_zh.md","docs/polycrystal_task_tracker.csv","results/polycrystal_w15/w15_calibration_newton_report.json","results/polycrystal_w15/safe_predictor_optimization_report.json","results/polycrystal_w14/optimized_validation_report.json"]]
    paths+=sorted(p for p in (w/"assets").rglob("*") if p.is_file())
    paths+=sorted(p for p in (w/"newton").glob("*/*") if p.is_file() and p.name in {"run_summary.json","predict_log.csv.gz","final_stress_ip.csv.gz","analysis.msg","analysis.sta"})
    unique=sorted({p.resolve() for p in paths},key=lambda p:str(p.relative_to(root)).replace("\\","/")); missing=[str(p) for p in unique if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    m={"schema_version":"polycrystal_w15_manifest_v1","scope":"Calibration-only path-routed real Newton diagnostic; E01/E02 blocked, no new final RVE opened","artifacts":[{"path":str(p.relative_to(root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha(p)} for p in unique]}
    (w/"w15_artifact_manifest.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8",newline="\n"); print(json.dumps({"artifacts":len(m["artifacts"]),"bytes":sum(x["bytes"] for x in m["artifacts"])}))


if __name__=="__main__": main()
