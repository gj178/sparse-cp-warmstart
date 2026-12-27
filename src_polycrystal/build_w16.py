"""Manifest for W16 path experts, routed Newton and alternating timing."""
from __future__ import annotations
import hashlib,json
from pathlib import Path


def sha(p:Path)->str:
    d=hashlib.sha256()
    with p.open("rb") as h:
        for b in iter(lambda:h.read(1024*1024),b""): d.update(b)
    return d.hexdigest()


def main()->None:
    root=Path(__file__).resolve().parents[1]; w=root/"results/polycrystal_w16"
    paths=[root/p for p in ["src_polycrystal/w16_path_experts.py","src_polycrystal/w16_evaluate.py","src_polycrystal/w16_timing.py","src_polycrystal/build_w16.py","src_polycrystal/w15_multipath_newton.py","tests/test_polycrystal_w16.py","docs/polycrystal_w16/w16_optimization_delivery_zh.md","docs/polycrystal_task_tracker.csv","results/polycrystal_w16/path_experts_validation_report.json","results/polycrystal_w16/routed_experts_newton_report.json","results/polycrystal_w16/alternating_timing_report.json","results/polycrystal_w16/w16_optimization_summary.json","results/polycrystal_w15/safe_predictor_optimization_report.json"]]
    paths+=sorted((root/"data_polycrystal_w16").glob("*.json"))
    paths+=sorted((root/"models/polycrystal_w16").glob("*/*/student.pt"))
    paths+=sorted(p for p in (w/"training").glob("*") if p.is_file() and p.suffix in {".json",".csv"})
    paths+=sorted(p for p in (w/"assets").rglob("*") if p.is_file())
    paths+=sorted(p for p in (w/"timing").glob("*/*") if p.is_file())
    labels=["cal_tension_path32_record","cal_tension_path32_hybrid","cal_compression_path32_record","cal_compression_path32_hybrid","cal_shear_path32_record","cal_shear_path32_hybrid","cal_compression_off","cal_shear_off","cal_nonprop_off","cal_nonprop_distill5_record","cal_nonprop_distill5_hybrid","cal_nonprop_distill5_hybrid_alpha025","cal_nonprop_distill5_hybrid_gate336","cal_nonprop_distill5_hybrid_pre000478_a025"]
    for label in labels:
        for name in ("run_summary.json","predict_log.csv.gz","final_stress_ip.csv.gz","analysis.msg","analysis.sta"):
            p=root/"results/polycrystal_w15/newton"/label/name
            if p.is_file(): paths.append(p)
    unique=sorted({p.resolve() for p in paths},key=lambda p:str(p.relative_to(root)).replace("\\","/")); missing=[str(p) for p in unique if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    m={"schema_version":"polycrystal_w16_manifest_v1","scope":"Per-path compact experts + safe nonprop pregate; calibration routed non-silent real Newton; the three historical silent pairs load the W9 H32 asset and are not W16 expert timing; matched W16 evidence is in W19; no final","artifacts":[{"path":str(p.relative_to(root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha(p)} for p in unique]}
    (w/"w16_artifact_manifest.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8",newline="\n"); print(json.dumps({"artifacts":len(m["artifacts"]),"bytes":sum(x["bytes"] for x in m["artifacts"])}))


if __name__=="__main__": main()
