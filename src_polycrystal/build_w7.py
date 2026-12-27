"""Build W7/W8 delivered evidence manifest."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = [
        "src_polycrystal/w7_poly_capture.py", "src_polycrystal/w7_zero_shot.py",
        "src_polycrystal/extract_w7_final_stress.py", "tests/test_polycrystal_w7.py",
        "data_polycrystal_w7/development/DEV-R0-UNIAXIAL-accepted-v1.h5",
        "results/polycrystal_w7/d01_capture_summary.json",
        "results/polycrystal_w7/d02_zero_shot_metrics.json",
        "results/polycrystal_w7/d02_zero_shot_metrics_by_increment.csv",
        "results/polycrystal_w7/d02_predictions_primary_ensemble.npz",
        "results/polycrystal_w7/s04_online_parity.json",
        "results/polycrystal_w7/fortran_zeroshot_record.csv.gz",
        "results/polycrystal_w7/final_stress_ip.csv",
    ]
    paths += [f"models/online_consistent_v3/cubic_seed{s}/gru64.pt" for s in (20261224, 20261225, 20261226, 20261227, 20261228)]
    missing=[x for x in paths if not (root/x).is_file()]
    if missing: raise FileNotFoundError(missing)
    manifest={"schema_version":"polycrystal_w7_manifest_v1","artifacts":[{"path":x,"bytes":(root/x).stat().st_size,"sha256":sha(root/x)} for x in paths]}
    (root/"results/polycrystal_w7/w7_artifact_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({"artifacts":len(paths)}))
if __name__=="__main__": main()
