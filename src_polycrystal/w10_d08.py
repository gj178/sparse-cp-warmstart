"""Aggregate D08 five compact GRU32 student seeds (validation-only selection)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENTS = ROOT / "results/polycrystal_w9/students"
W10 = ROOT / "results/polycrystal_w10"
SEEDS = [20261224, 20261225, 20261226, 20261227, 20261228]


def main() -> None:
    rows = []
    for seed in SEEDS:
        m = json.loads((STUDENTS / f"compact_gru32_seed{seed}_metrics.json").read_text(encoding="utf-8"))
        rows.append({
            "seed": seed, "parameters": m["parameters"], "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
            "elapsed_s": m["elapsed_s"], "model": m["model"], "model_sha256": m["model_sha256"],
            "validation_component_RMSE_MPa": m["validation"]["component_RMSE_MPa"],
            "validation_component_MAE_MPa": m["validation"]["component_MAE_MPa"],
            "validation_mises_of_error_RMSE_MPa": m["validation"]["mises_of_error_RMSE_MPa"],
            "validation_max_abs_MPa": m["validation"]["max_abs_component_error_MPa"],
            "train_rve_ids": m["train_rve_ids"], "validation_rve_ids": m["validation_rve_ids"],
        })
    vals = [r["validation_component_RMSE_MPa"] for r in rows]
    mean = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
    payload = {
        "schema_version": "polycrystal_w10_d08_compact_students_v1",
        "status": "five_fixed_configuration_student_seeds_complete_validation_only",
        "architecture": "distilled compact GRU hidden32, 6342 parameters, same teacher ensemble and train-only normalizer",
        "selection": "all five seeds retained; validation mean/SD reported, no final002 used for selection",
        "rows": rows,
        "validation_component_RMSE_MPa": {"mean": mean, "sample_sd_ddof1": sd, "min": min(vals), "max": max(vals), "range": max(vals) - min(vals)},
        "interpretation": "Model random seed is a nuisance source, not an independent RVE replicate. W9 selected seed20261224 was the best of five validation values; using only that seed would overstate typical student accuracy. All five must be carried into W12-W13 multipath retraining/reporting.",
    }
    path = W10 / "d08_student_seed_summary.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(payload["validation_component_RMSE_MPa"]))


if __name__ == "__main__":
    main()
