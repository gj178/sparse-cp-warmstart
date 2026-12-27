"""Checksum manifest for the post-W18 matched W16 silent timing."""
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
    out = root / "results/polycrystal_w19"
    paths = [
        root / "src_polycrystal/w19_matched_silent_timing.py",
        root / "src_polycrystal/build_w19.py",
        root / "tests/test_polycrystal_w19.py",
        root / "docs/polycrystal_w19/w19_matched_silent_timing_zh.md",
        out / "tension_matched_timing_report.json",
    ]
    paths += sorted(p for p in (out / "runs").rglob("*") if p.is_file())
    unique = sorted(
        {p.resolve() for p in paths},
        key=lambda p: str(p.relative_to(root)).replace("\\", "/"),
    )
    manifest = {
        "schema_version": "polycrystal_w19_artifact_manifest_v1",
        "scope": (
            "Actual W16 validation-best tension expert; four counterbalanced "
            "silent on/off pairs on one calibration RVE; no final or general-speed claim"
        ),
        "artifacts": [
            {
                "path": str(p.relative_to(root)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": sha(p),
            }
            for p in unique
        ],
    }
    (out / "w19_artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"artifacts": len(unique), "bytes": sum(x["bytes"] for x in manifest["artifacts"])}))


if __name__ == "__main__":
    main()
