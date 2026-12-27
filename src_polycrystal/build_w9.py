"""Build the deterministic W9 inference-optimization manifest."""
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
    paths += sorted((root / "src_polycrystal").glob("w9_*.py"))
    paths += [root / "src_polycrystal/build_w9.py", root / "tests/test_polycrystal_w9.py", root / "docs/polycrystal_w9/w9_inference_optimization_zh.md", root / "docs/polycrystal_task_tracker.csv"]
    paths += [root / p for p in [
        "results/polycrystal_w9/w9_optimization_protocol.json", "results/polycrystal_w9/generated_confirmation_input.json",
        "results/polycrystal_w9/optimization_summary.json", "results/polycrystal_w8/newton/real_newton_summary.json",
        "results/polycrystal_w8/assets/poly_gru_ensemble5/asset_manifest.json",
    ]]
    paths += sorted((root / "data_polycrystal_w9").rglob("*.h5"))
    paths += sorted((root / "models/polycrystal_w9").rglob("*.pt"))
    for target in ("capture", "students"):
        paths += sorted(p for p in (root / "results/polycrystal_w9" / target).rglob("*") if p.is_file() and p.suffix in {".json", ".csv"})
    paths += sorted(p for p in (root / "results/polycrystal_w9/assets").rglob("*") if p.is_file() and (p.name == "asset_manifest.json" or p.suffix == ".bin"))
    paths += sorted(p for p in (root / "results/polycrystal_w9/newton").glob("*/*") if p.is_file() and p.name in {"job_summary.json", "predict_log.csv.gz", "final_stress_ip.csv.gz", "analysis.msg", "analysis.sta"})
    unique = sorted({p.resolve() for p in paths if p.is_file() and p.name != "students_training.console.log"}, key=lambda p: str(p.relative_to(root)).replace("\\", "/"))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {
        "schema_version": "polycrystal_w9_manifest_v1",
        "scope": "inference-cost optimization after W8; compact distilled GRU32 + early per-increment cache + silent production; reserved FINAL-A-002 single confirmation",
        "artifacts": [{"path": str(p.relative_to(root)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)} for p in unique],
        "large_ignored_local_only": ["temp_w9_capture", "temp_w9_online", "results/polycrystal_w9/raw (deleted after hash)", "results/polycrystal_w9/newton/*/console.log"],
    }
    out = root / "results/polycrystal_w9/w9_artifact_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"artifacts": len(manifest["artifacts"]), "bytes_hashed": sum(x["bytes"] for x in manifest["artifacts"])}))


if __name__ == "__main__":
    main()
