"""Render the frozen confirmatory cohort with the fixed N=96 Abaqus grid."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "boundary_confirmatory_fixed96_v1.json"
OUT = ROOT / "experiments" / "boundary_method_2026" / "confirm_inputs" / "N96"


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    n = int(cfg["grid"]["requested_increments"])
    manifest = {r["trajectory_id"]: r for r in cfg["trajectories"]}
    rendered = []
    for pid, meta in manifest.items():
        source = (
            ROOT / "abaqus" / "formal_v1" / "runs" / pid / f"{pid}.inp"
        ).read_text(encoding="ascii")
        match = re.search(r"\*Static\n([^\n]+)", source)
        original = [float(value) for value in match.group(1).split(",")]
        duration = original[1]
        if abs(duration - meta["duration_s"]) > 1e-9:
            raise RuntimeError(f"{pid}: duration differs from frozen manifest")
        dt = duration / n
        fields = [dt, duration, dt, dt]
        text = (
            source[: match.start(1)]
            + ", ".join(f"{value:.16g}" for value in fields)
            + source[match.end(1) :]
        )
        folder = OUT / pid
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{pid}.inp"
        target.write_text(text, encoding="ascii", newline="\n")
        rendered.append(
            {
                "trajectory_id": pid,
                "path": str(target.relative_to(ROOT)).replace("\\", "/"),
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "requested_dt": dt,
            }
        )
    (OUT / "rendered_inputs.json").write_text(
        json.dumps(
            {
                "protocol": cfg["version"],
                "protocol_sha256": hashlib.sha256(CFG.read_bytes()).hexdigest(),
                "n": n,
                "files": rendered,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("rendered", len(rendered), "confirmatory inputs")


if __name__ == "__main__":
    main()
