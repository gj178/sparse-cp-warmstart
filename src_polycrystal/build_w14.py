"""Manifest for W14 validation-only optimization."""
from __future__ import annotations
import hashlib,json
from pathlib import Path


def sha(p: Path)->str:
    d=hashlib.sha256()
    with p.open("rb") as h:
        for b in iter(lambda:h.read(1024*1024),b""): d.update(b)
    return d.hexdigest()


def main()->None:
    root=Path(__file__).resolve().parents[1]; w=root/"results/polycrystal_w14"
    paths=[root/p for p in ["src_polycrystal/w14_distill_train.py","src_polycrystal/w14_analyze.py","src_polycrystal/build_w14.py","tests/test_polycrystal_w14.py","docs/polycrystal_w14/w14_optimization_zh.md","docs/polycrystal_task_tracker.csv","results/polycrystal_w14/optimized_validation_report.json","results/polycrystal_w12/w13_multipath_gate_report.json","data_polycrystal_w12/normalizer_multipath_train_only_v1.json"]]
    paths+=sorted((root/"models/polycrystal_w14").glob("*/student.pt"))
    paths+=sorted(p for p in (w/"training").glob("*") if p.is_file() and p.suffix in {".json",".csv"})
    unique=sorted({p.resolve() for p in paths},key=lambda p:str(p.relative_to(root)).replace("\\","/")); missing=[str(p) for p in unique if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    m={"schema_version":"polycrystal_w14_manifest_v1","scope":"Validation-only path-balanced inherited-teacher distillation optimization; no calibration/final or Newton claims","artifacts":[{"path":str(p.relative_to(root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha(p)} for p in unique]}
    (w/"w14_artifact_manifest.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8",newline="\n"); print(json.dumps({"artifacts":len(m["artifacts"])}))


if __name__=="__main__": main()
