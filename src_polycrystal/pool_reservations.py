"""W5/M06 seed reservations for future independent RVE pools (no data yet)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


CAPACITY = {"development": 8, "train": 32, "calibration": 16, "final": 32}
TEXTURES = ("A_uniform_reference", "B_weak_cube_sensitivity")


def _seed(namespace: str, split: str, texture: str, slot: int) -> int:
    material = f"polycrystal-v1|{namespace}|{split}|{texture}|{slot:04d}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return 1 + value % 2_000_000_000


def generate(output_dir: Path) -> dict[str, Any]:
    records = []
    for split in ("development", "train", "calibration", "final"):
        for texture in TEXTURES:
            for slot in range(1, CAPACITY[split] + 1):
                records.append(
                    {
                        "rve_id": f"PC-RVE-{split.upper()}-{texture[0]}-{slot:03d}",
                        "split_role": split,
                        "texture_candidate": texture,
                        "slot": slot,
                        "morphology_seed": _seed("morphology-PCG64", split, texture, slot),
                        "orientation_seed": _seed("orientation-PCG64", split, texture, slot),
                        "selected_for_run": False,
                        "data_generated": False,
                    }
                )
    ids = [row["rve_id"] for row in records]
    morph = [row["morphology_seed"] for row in records]
    orient = [row["orientation_seed"] for row in records]
    all_seeds = morph + orient
    if len(records) != 176 or len(set(ids)) != len(ids) or len(set(all_seeds)) != len(all_seeds):
        raise AssertionError("pool reservation identifiers or seeds are not unique")
    manifest = {
        "schema_version": "polycrystal_m06_pool_reservations_v1",
        "status": "w5_seed_reservations_only_not_final_split_or_sample_size",
        "note": "Reservations prevent accidental reuse of planned RVE seeds. D03 will freeze the actual split manifest and D07 the sample size; no RVE data or trajectory exist under these reservations yet.",
        "reserved_capacity_per_texture": CAPACITY,
        "texture_candidates": list(TEXTURES),
        "total_reserved_rves": len(records),
        "checks": {"unique_rve_ids": True, "unique_morphology_seeds": True, "unique_orientation_seeds": True, "morphology_and_orientation_namespaces_disjoint": len(set(all_seeds)) == len(all_seeds)},
        "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "m06_pool_seed_reservations.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    with (output_dir / "m06_pool_seed_reservations.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["rve_id", "split_role", "texture_candidate", "slot", "morphology_seed", "orientation_seed", "selected_for_run", "data_generated"]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    summary = generate(root / "results" / "polycrystal_w45")
    print(json.dumps({"records": summary["total_reserved_rves"], "unique": summary["checks"]}))

