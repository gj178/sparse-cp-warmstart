"""Build W12-W13 multipath delivery manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]; w12 = root / "results/polycrystal_w12"
    paths: list[Path] = []
    paths += [root / "src_polycrystal" / n for n in ["w12_multipath.py", "w12_normalize.py", "w13_multipath_train.py", "w12_analyze.py", "build_w12.py"]]
    paths += [root / "tests/test_polycrystal_w12.py", root / "docs/polycrystal_w12/w12_w13_delivery_zh.md", root / "docs/polycrystal_task_tracker.csv"]
    paths += [root / p for p in ["results/polycrystal_w12/d09_multipath_registry.json", "results/polycrystal_w12/d07_final_pool_amendment_proposal.json", "results/polycrystal_w12/w13_multipath_gate_report.json", "data_polycrystal_w12/normalizer_multipath_train_only_v1.json", "data_polycrystal_w10/multipath/PC-RVE-TRAIN-A-001__W5_UNIAXIAL_COMPRESSION-accepted-v1.h5"]]
    paths += sorted((root / "data_polycrystal_w12/multipath").glob("*.h5"))
    paths += sorted(p for p in (root / "experiments/polycrystal_w12/d09/inputs").glob("*.inp"))
    paths += sorted(p for p in (w12 / "capture").glob("*/*") if p.is_file() and p.name in {"capture_summary.json", "run_status.json", "analysis.sta", "analysis.msg"})
    paths += sorted(p for p in (w12 / "training").glob("*") if p.is_file() and p.suffix in {".json", ".csv"})
    paths += sorted((root / "models/polycrystal_w12").glob("*/student.pt"))
    unique = sorted({p.resolve() for p in paths}, key=lambda p: str(p.relative_to(root)).replace("\\", "/"))
    missing = [str(p) for p in unique if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    manifest = {"schema_version": "polycrystal_w12_w13_manifest_v1", "scope": "D09 four path families across train/validation/calibration; train-only normalizer; D10 five GRU32 multipath seeds; G13 validation screen", "artifacts": [{"path": str(p.relative_to(root)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)} for p in unique], "large_ignored_local_only": ["temp_w12_capture", "results/polycrystal_w12/raw (deleted after conversion)", "results/polycrystal_w12/training_five_seeds.console.log"]}
    out = w12 / "w12_w13_artifact_manifest.json"; out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"); print(json.dumps({"artifacts": len(manifest["artifacts"]), "bytes_hashed": sum(x["bytes"] for x in manifest["artifacts"])}))


if __name__ == "__main__": main()
