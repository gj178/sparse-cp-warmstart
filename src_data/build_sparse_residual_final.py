"""Freeze and render the new held-out cohort for the sparse-residual study."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest_path = ROOT / "configs/formal_manifest_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["trajectories"]
    old_gate = {
        x["orientation_id"] for x in json.loads(
            (ROOT / "configs/independent_online_v3_calibration.json").read_text()
        )["trajectories"]
    }
    old_confirm = {
        x["orientation_id"] for x in json.loads(
            (ROOT / "configs/boundary_confirmatory_fixed96_v1.json").read_text()
        )["trajectories"]
    }
    train_val = {
        x["orientation_id"] for x in manifest
        if x["split"] in {"train", "validation"}
    }
    calibration = [x for x in manifest if x["split"] == "calibration"]
    available = sorted({
        x["orientation_id"] for x in calibration
    } - old_gate - old_confirm - train_val)
    # Metadata-only deterministic selection: first four remaining orientation IDs.
    selected_orientations = available[:4]
    families = [
        "M_tension", "M_compression", "C_symmetric",
        "B_variable", "S_shear", "R_rate",
    ]
    selected = []
    for orientation in selected_orientations:
        for family in families:
            eligible = [
                x for x in calibration
                if x["orientation_id"] == orientation and x["family"] == family
            ]
            if not eligible:
                raise RuntimeError(f"missing cell {orientation}/{family}")
            selected.append(eligible[0])
    if len(selected) != 24:
        raise RuntimeError(len(selected))

    n = 96
    input_root = ROOT / "experiments/sparse_residual_2026/final_inputs/N96"
    rendered = []
    for meta in selected:
        pid = meta["trajectory_id"]
        source = ROOT / "abaqus/formal_v1/runs" / pid / f"{pid}.inp"
        text = source.read_text(encoding="ascii")
        match = re.search(r"\*Static\n([^\n]+)", text)
        if not match:
            raise RuntimeError(f"no static line: {pid}")
        original = [float(v) for v in match.group(1).split(",")]
        duration = original[1]
        dt = duration / n
        fields = [dt, duration, dt, dt]
        rendered_text = (
            text[:match.start(1)]
            + ", ".join(f"{v:.16g}" for v in fields)
            + text[match.end(1):]
        )
        folder = input_root / pid
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{pid}.inp"
        target.write_text(rendered_text, encoding="ascii", newline="\n")
        rendered.append({
            "trajectory_id": pid,
            "family": meta["family"],
            "orientation_id": meta["orientation_id"],
            "input_sha256": sha(target),
            "duration_s": duration,
            "requested_dt": dt,
        })
    input_info = {
        "protocol": "sparse_residual_final_v1",
        "n": n,
        "files": rendered,
    }
    (input_root / "rendered_inputs.json").write_text(
        json.dumps(input_info, indent=2), encoding="utf-8"
    )

    methods = {
        "persistence": {
            "mode": "record", "short": "per",
            "description": "previous committed stress; no predictor override",
        },
        "classical_beta050": {
            "mode": "classic", "beta": 0.5, "rule": "fixed", "short": "c050",
            "description": "previous fixed beta baseline, rerun in the new module",
        },
        "classical_step004": {
            "mode": "classic", "beta": 0.5, "rule": "step_size",
            "step_scale": 0.004, "short": "step",
            "description": "development-selected cheap base: beta/(1+norm(dstrain)/0.004)",
        },
        "gru_unconditional": {
            "mode": "hybrid", "predict_alpha": 1.0, "short": "gruu",
            "library": "experiments/online_consistent_v3/compiled_online",
            "assets": "experiments/online_consistent_v3/online_model",
            "description": "original v3 seed 20261224 GRU on every state",
        },
        "gru_cos099": {
            "mode": "hybrid", "predict_alpha": 1.0, "short": "grg9",
            "library": "experiments/online_consistent_v3/compiled_gated",
            "assets": "experiments/online_consistent_v3/online_model",
            "description": "original v3 seed 20261224; writes only at cosine<=0.99, full recurrence always computed",
        },
        "sparse_gate090_alpha075": {
            "mode": "hybrid", "beta": 0.5, "rule": "step_size",
            "step_scale": 0.004, "scale": 0.75, "cos_max": 0.90,
            "max_norm": 60.0, "short": "sprs",
            "description": "feed-forward residual evaluated only at development-calibrated deep reversals",
        },
    }
    model = ROOT / "models/sparse_residual_2026/mlp_step004_h24_seed20261226"
    cfg = {
        "version": "sparse_residual_final_v1",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "role": "new internally frozen final evaluation; no new-method outcome read before freeze",
        "study": "final_v1",
        "n": n,
        "input_root": "experiments/sparse_residual_2026/final_inputs/N96",
        "selection": {
            "source_split": "calibration",
            "available_orientations": available,
            "selected_orientations": selected_orientations,
            "families": families,
            "rule": "first four remaining metadata-only orientation IDs; first manifest trajectory per orientation-family cell",
            "overlap_with_old_gate": sorted(set(selected_orientations) & old_gate),
            "overlap_with_old_confirm": sorted(set(selected_orientations) & old_confirm),
            "overlap_with_train_validation": sorted(set(selected_orientations) & train_val),
        },
        "frozen_choices": {
            "classical_rule": "beta/(1+dstrain_tensor_norm/0.004), beta=0.5",
            "event_detector": "successive DSTRAN tensor cosine<=0.99",
            "utility_gate": "activate only at cosine<=0.90; calibrated from actual paired Newton labels on development cohort",
            "residual_scale": 0.75,
            "prediction_norm_cap_mpa": 60.0,
            "model": str(model.relative_to(ROOT)).replace("\\", "/"),
            "model_sha256": sha(model / "residual_mlp.pt"),
            "asset_sha256": sha(model / "residual_mlp.bin"),
        },
        "manifest_sha256": sha(manifest_path),
        "trajectories": rendered,
        "methods": methods,
    }
    cfg_path = ROOT / "configs/sparse_residual_final_v1.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(json.dumps({
        "config_sha256": sha(cfg_path),
        "available_orientations": available,
        "selected_orientations": selected_orientations,
        "trajectory_ids": [x["trajectory_id"] for x in rendered],
        "methods": list(methods),
    }, indent=2))


if __name__ == "__main__":
    main()
