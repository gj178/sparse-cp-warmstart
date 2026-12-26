"""Render the pre-registered fixed-step large-increment cohort."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments" / "large_increment_v3" / "cohort_inputs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/large_increment_fixed_v3.json"
    )
    args = parser.parse_args()
    config = ROOT / args.config
    fixed = json.loads(config.read_text(encoding="utf-8"))
    n = int(fixed["n_fixed_increments"])
    cohort = json.loads(
        (
            ROOT / "configs" / "independent_online_v3_calibration.json"
        ).read_text(encoding="utf-8")
    )
    for record in cohort["trajectories"]:
        pid = record["trajectory_id"]
        source = (
            ROOT / "abaqus" / "formal_v1" / "runs" / pid / f"{pid}.inp"
        ).read_text(encoding="ascii")
        match = re.search(r"\*Static\n([^\n]+)", source)
        original = [float(value) for value in match.group(1).split(",")]
        duration = original[1]
        dt = duration / n
        fixed_fields = [dt, duration, dt, dt]
        text = (
            source[: match.start(1)]
            + ", ".join(f"{value:.16g}" for value in fixed_fields)
            + source[match.end(1) :]
        )
        output = BASE / f"N{n}" / pid
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{pid}.inp").write_text(text, encoding="ascii")
    print("rendered fixed-step inputs", len(cohort["trajectories"]), "N", n)


if __name__ == "__main__":
    main()
