"""Build the deterministic W8 artifact manifest."""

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
    root = Path(__file__).resolve().parents[1]
    paths: list[Path] = []
    explicit = [
        "docs/polycrystal_w8/w8_d03_d06_delivery_zh.md",
        "docs/polycrystal_task_tracker.csv",
        "results/polycrystal_w6/m06_candidate_pool_manifest.json",
        "results/polycrystal_w8/d03_frozen_split.json",
        "results/polycrystal_w8/generated_inputs.json",
        "results/polycrystal_w8/gate_selection_calibration.json",
        "results/polycrystal_w8/fortran_poly_parity.json",
        "results/polycrystal_w8/evaluation/increment_metrics.json",
        "results/polycrystal_w8/newton/real_newton_summary.json",
        "data_polycrystal_w8/normalizer_d03_train_only_v1.json",
        "tests/test_polycrystal_w8.py",
    ]
    explicit += sorted(str(p.relative_to(root)).replace("\\", "/") for p in (root / "src_polycrystal").glob("w8_*.py"))
    explicit += ["src_polycrystal/extract_w8_final_stress.py", "src_polycrystal/build_w8.py"]
    paths += [root / item for item in explicit]
    paths += sorted((root / "data_polycrystal_w8").rglob("*.h5"))
    paths += sorted((root / "models/polycrystal_w8").rglob("*.pt"))
    for target in ("capture", "training"):
        paths += sorted(p for p in (root / "results/polycrystal_w8" / target).rglob("*") if p.is_file() and p.suffix in {".json", ".csv"})
    paths += sorted(p for p in (root / "results/polycrystal_w8/assets").rglob("*") if p.is_file() and (p.name == "asset_manifest.json" or p.suffix == ".bin"))
    paths += sorted(p for p in (root / "results/polycrystal_w8/newton").glob("*/*") if p.is_file() and (p.name in {"job_summary.json", "predict_log.csv.gz", "final_stress_ip.csv.gz", "analysis.msg", "analysis.sta"}))
    # Keep deterministic path order and reject duplicates or missing evidence.
    unique = sorted({p.resolve() for p in paths}, key=lambda p: str(p.relative_to(root)).replace("\\", "/"))
    missing = [str(p) for p in unique if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {
        "schema_version": "polycrystal_w8_manifest_v1",
        "scope": "D03 frozen five-RVE uniaxial pilot; D04 five poly GRUs; one sparse MLP screen; D06 calibrated gate and real Newton evaluation",
        "artifacts": [{"path": str(p.relative_to(root)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)} for p in unique],
        "large_ignored_local_only": ["results/polycrystal_w8/raw", "temp_w8_capture", "temp_w8_online", "results/polycrystal_w8/capture/*/w8_*.console.log"],
    }
    out = root / "results/polycrystal_w8/w8_artifact_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"artifacts": len(manifest["artifacts"]), "bytes_hashed": sum(x["bytes"] for x in manifest["artifacts"])}))


if __name__ == "__main__":
    main()
