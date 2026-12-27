"""Build W10-W11 delivery manifest."""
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
    w10 = root / "results/polycrystal_w10"
    paths: list[Path] = []
    paths += sorted((root / "src_polycrystal").glob("w10_*.py"))
    paths += [root / "src_polycrystal/build_w10.py", root / "tests/test_polycrystal_w10.py"]
    paths += sorted(p for p in (root / "docs/polycrystal_w10").glob("*.md"))
    paths += [root / p for p in [
        "results/polycrystal_w10/m07_evidence_review_packet.json", "results/polycrystal_w10/d07_power_report.json",
        "results/polycrystal_w10/s07_timebox_decision.json", "results/polycrystal_w10/d08_student_seed_summary.json",
        "results/polycrystal_w10/d09/compression_input.json", "results/polycrystal_w10/d09/capture/capture_summary.json",
        "results/polycrystal_w10/d09/capture/run_status.json", "results/polycrystal_w10/d09/capture/analysis.sta",
        "results/polycrystal_w10/d09/capture/analysis.msg", "results/polycrystal_w8/newton/real_newton_summary.json",
        "results/polycrystal_w9/optimization_summary.json", "docs/polycrystal_task_tracker.csv",
    ]]
    paths += sorted((root / "data_polycrystal_w10").rglob("*.h5"))
    for seed in (20261224, 20261225, 20261226, 20261227, 20261228):
        paths += [root / f"results/polycrystal_w9/students/compact_gru32_seed{seed}_metrics.json", root / f"results/polycrystal_w9/students/compact_gru32_seed{seed}_history.csv"]
        if seed != 20261224:
            paths += [root / f"models/polycrystal_w9/compact_gru32_seed{seed}/student.pt"]
    paths += sorted(p for p in (w10 / "s06_generated").glob("*.f"))
    for label in ("s06_serial_c1", "s06_parallel_c2"):
        paths += [w10 / f"s06/{label}/run_summary.json", w10 / f"s06/{label}/analysis.msg", w10 / f"s06/{label}/analysis.sta", w10 / f"s06/{label}/final_stress_ip.csv.gz"]
    unique = sorted({p.resolve() for p in paths}, key=lambda p: str(p.relative_to(root)).replace("\\", "/"))
    missing = [str(p) for p in unique if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {
        "schema_version": "polycrystal_w10_w11_manifest_v1",
        "scope": "M07 evidence review packet; D08 five compact students; S06 index-local state/fixed counters/serial-vs-2CPU; D07 power proposal; S07 timebox no-go; D09 first compression path",
        "artifacts": [{"path": str(p.relative_to(root)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)} for p in unique],
        "large_ignored_local_only": ["temp_w10_s06", "temp_w10_d09", "results/polycrystal_w10/d09/raw (deleted after conversion)", "results/polycrystal_w10/d08_students_remaining.console.log"],
    }
    out = w10 / "w10_w11_artifact_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"artifacts": len(manifest["artifacts"]), "bytes_hashed": sum(x["bytes"] for x in manifest["artifacts"])}))


if __name__ == "__main__":
    main()
