"""Build every week-1 polycrystal artifact from the frozen W1 configurations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from .abaqus_export import build_voxel_mesh, parse_generated_deck, write_abaqus_geometry_deck
from .audit_online_state import run_audit, write_audit
from .figures import render_morphology, render_orientations
from .orientations import (
    cubic_misorientation_deg,
    orientation_diagnostics,
    rotation_from_bunge_deg,
    sample_uniform_so3,
    sample_weak_cube,
)
from .rve import build_morphology, grain_statistics, interface_statistics


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float(value: float) -> str:
    return format(float(value), ".17g")


def _write_geometry_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    fields = ["grain_id", "site_x", "site_y", "site_z", "element_count", "volume_fraction"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow(
                [
                    row["grain_id"],
                    _float(row["site_x"]),
                    _float(row["site_y"]),
                    _float(row["site_z"]),
                    row["element_count"],
                    _float(row["volume_fraction"]),
                ]
            )


def _write_orientation_csv(path: Path, angles: np.ndarray, cube_component: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["grain_id", "phi1_deg", "Phi_deg", "phi2_deg", "cube_component"])
        for grain, ((phi1, big_phi, phi2), flagged) in enumerate(zip(angles, cube_component), start=1):
            writer.writerow([grain, _float(phi1), _float(big_phi), _float(phi2), int(flagged)])


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _risk_csv(path: Path, risks: list[dict[str, str]]) -> None:
    fields = ["id", "severity", "topic", "finding", "evidence", "required_change"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(risks)


def build(root: Path, rve_config_path: Path, output_dir: Path) -> dict[str, Any]:
    config = json.loads(rve_config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != "polycrystal_rve_generator_v1":
        raise ValueError("unsupported RVE configuration schema")
    morphology_cfg = config["morphology"]
    grain_count = int(morphology_cfg["grain_count"])
    resolution_values = [int(item) for item in morphology_cfg["resolution"]]
    if len(set(resolution_values)) != 1:
        raise ValueError("W1 voxel generator requires a cubic resolution")
    resolution = resolution_values[0]
    morphology = build_morphology(grain_count, resolution, int(morphology_cfg["seed"]))
    mesh = build_voxel_mesh(morphology.labels)
    grain_rows = grain_statistics(morphology)

    orientation_sets: dict[str, dict[str, np.ndarray]] = {}
    for specification in config["orientation_sets"]:
        orientation_id = specification["id"]
        count = int(specification["count"])
        if count != grain_count:
            raise ValueError(f"{orientation_id} count differs from grain count")
        distribution = specification["distribution"]
        if distribution["kind"] == "uniform_so3":
            sample = sample_uniform_so3(count, int(specification["seed"]))
        elif distribution["kind"] == "mixture" and distribution["cube_fraction"] is not None:
            sample = sample_weak_cube(
                count,
                int(specification["seed"]),
                cube_fraction=float(distribution["cube_fraction"]),
                sigma_rad=float(distribution["sigma_rad"]),
            )
        else:
            raise ValueError(f"unsupported distribution for {orientation_id}")
        orientation_sets[orientation_id] = sample

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_geometry_csv(output_dir / "rve30_grain_sites_and_volumes.csv", grain_rows)
    orientation_summaries: dict[str, Any] = {}
    for specification in config["orientation_sets"]:
        orientation_id = specification["id"]
        sample = orientation_sets[orientation_id]
        angles = sample["angles_deg"]
        flags = sample["cube_component"].astype(bool)
        _write_orientation_csv(output_dir / f"orientations_{orientation_id}.csv", angles, flags)
        summary = orientation_diagnostics(angles)
        summary.update(
            {
                "generator": specification["generator"],
                "seed": int(specification["seed"]),
                "cube_flagged_count": int(np.count_nonzero(flags)),
                "cube_alerted_grain_ids": [int(index + 1) for index in np.flatnonzero(flags)],
            }
        )
        orientation_summaries[orientation_id] = summary

    # Both texture candidates use the identical morphology and mesh.  Separate
    # decks make the second candidate directly usable without regenerating it.
    deck_relatives = {
        "A_uniform30": Path(config["artifacts"]["reference_mesh_A_uniform30"]),
        "B_weak_cube30": Path(config["artifacts"]["sensitivity_mesh_B_weak_cube30"]),
    }
    deck_roundtrips: list[dict[str, Any]] = []
    for orientation_id, mesh_relative in deck_relatives.items():
        mesh_path = root / mesh_relative
        orientation_spec = next(item for item in config["orientation_sets"] if item["id"] == orientation_id)
        write_abaqus_geometry_deck(
            mesh_path,
            mesh,
            orientation_sets[orientation_id]["angles_deg"],
            rve_id=config["rve_id"],
            morph_seed=int(morphology_cfg["seed"]),
            orientation_seed=int(orientation_spec["seed"]),
            material_id=int(config["abaqus_orientation_convention"]["native_material_id"]),
            orientation_name=orientation_id,
        )
        parsed = parse_generated_deck(mesh_path)
        if len(parsed["nodes"]) != (resolution + 1) ** 3 or len(parsed["elements"]) != resolution**3:
            raise AssertionError("independent deck parser disagrees on mesh counts")
        if len(parsed["materials"]) != grain_count:
            raise AssertionError("independent deck parser disagrees on material count")
        if any(abs(row[4] - 11.0) > 0.0 or abs(row[5]) > 0.0 for row in parsed["materials"]):
            raise AssertionError("native material id or readfromprops flag is wrong in deck")
        if [int(row[3]) for row in parsed["materials"]] != list(range(1, grain_count + 1)):
            raise AssertionError("feature ids do not cover grains 1..30 in deck")
        parsed_angles = np.array([row[:3] for row in parsed["materials"]])
        if float(np.max(np.abs(parsed_angles - orientation_sets[orientation_id]["angles_deg"]))) > 1.0e-8:
            raise AssertionError("serialized angles differ from source orientation table")
        deck_roundtrips.append(
            {
                "orientation_set": orientation_id,
                "path": str(mesh_relative).replace("\\", "/"),
                "sha256": sha256_file(mesh_path),
                "nodes_parsed": len(parsed["nodes"]),
                "elements_parsed": len(parsed["elements"]),
                "materials_parsed": len(parsed["materials"]),
                "feature_ids_parsed": [int(row[3]) for row in parsed["materials"]],
                "all_native_material_ids_11": all(abs(row[4] - 11.0) == 0.0 for row in parsed["materials"]),
                "max_abs_serialized_angle_difference_deg": float(
                    np.max(np.abs(parsed_angles - orientation_sets[orientation_id]["angles_deg"]))
                ),
            }
        )

    counts = np.bincount(morphology.labels.ravel(), minlength=grain_count)
    geometry_summary = {
        "schema_version": "polycrystal_rve_summary_v1",
        "rve_id": config["rve_id"],
        "status": config["status"],
        "generator_config": str(rve_config_path.relative_to(root)).replace("\\", "/"),
        "generator_config_sha256": sha256_file(rve_config_path),
        "algorithm": morphology_cfg["algorithm"],
        "normalized_domain": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        "periodic_axes": [0, 1, 2],
        "grain_count": grain_count,
        "morphology_seed": int(morphology_cfg["seed"]),
        "resolution": [resolution, resolution, resolution],
        "elements": int(len(mesh.connectivity)),
        "nodes": int(len(mesh.nodes)),
        "nodes_per_element": 8,
        "integration_points_per_element_assumed_for_C3D8": 8,
        "assumed_total_integration_points": int(len(mesh.connectivity) * 8),
        "assumed_total_displacement_dofs": int(len(mesh.nodes) * 3),
        "materials_in_reference_deck": grain_count,
        "native_oxford_material_id_per_grain": 11,
        "element_voxels": {"min": int(counts.min()), "max": int(counts.max()), "mean": float(counts.mean()), "std_population": float(counts.std())},
        "interface": interface_statistics(morphology),
        "orientation_sets": orientation_summaries,
        "decks_roundtrip": deck_roundtrips,
        "limits": [
            "W1 geometry/orientation candidate only; no mesh or RVE convergence claim",
            "Abaqus geometry deck contains only a neutral input-processing step; it has no load or boundary condition",
            "unit-cube coordinates are normalized; no physical grain size is calibrated",
            "grain boundaries are voxel interfaces, not cohesive elements"
        ]
    }
    _write_json(output_dir / "rve30_geometry_summary.json", geometry_summary)

    render_morphology(morphology.labels, output_dir / "fig_w1_rve30_morphology", grain_count=grain_count, seed=int(morphology_cfg["seed"]))
    render_orientations(
        orientation_sets["A_uniform30"]["angles_deg"],
        orientation_sets["A_uniform30"]["cube_component"].astype(bool),
        orientation_sets["B_weak_cube30"]["angles_deg"],
        orientation_sets["B_weak_cube30"]["cube_component"].astype(bool),
        output_dir / "fig_w1_orientation_candidates",
    )

    audit = write_audit(root, output_dir)
    _risk_csv(output_dir / "online_state_risk_register.csv", audit["risks"])

    # Manifest is deterministic and excludes itself.  It hashes code inputs,
    # frozen configs, generated evidence tables, figures, and model-only deck.
    artifact_relatives = [
        Path("configs/polycrystal_w1_scope.json"),
        rve_config_path.relative_to(root),
        Path("src_polycrystal/__init__.py"),
        Path("src_polycrystal/orientations.py"),
        Path("src_polycrystal/rve.py"),
        Path("src_polycrystal/abaqus_export.py"),
        Path("src_polycrystal/figures.py"),
        Path("src_polycrystal/audit_online_state.py"),
        Path("src_polycrystal/build_w1.py"),
    ]
    artifact_relatives.extend(deck_relatives.values())
    for pattern in (
        "rve30_grain_sites_and_volumes.csv",
        "orientations_*.csv",
        "rve30_geometry_summary.json",
        "online_state_audit.json",
        "online_state_risk_register.csv",
        "abaqus_datacheck_summary.json",
        "fig_w1_rve30_morphology.png",
        "fig_w1_rve30_morphology.pdf",
        "fig_w1_orientation_candidates.png",
        "fig_w1_orientation_candidates.pdf",
    ):
        artifact_relatives.extend(sorted(output_dir.glob(pattern)))
    unique_paths = sorted(
        {(path if path.is_absolute() else root / path).resolve() for path in artifact_relatives},
        key=lambda item: str(item.relative_to(root)).replace("\\", "/"),
    )
    manifest = {
        "schema_version": "polycrystal_w1_manifest_v1",
        "artifacts": [
            {
                "path": str(path.relative_to(root)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in unique_paths
        ],
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "environment_note": "PCG64 streams are seeded explicitly; measured source values are serialized to CSV so the RVE and orientations are reconstructible from evidence even without rerunning the sampler.",
    }
    _write_json(output_dir / "w1_artifact_manifest.json", manifest)
    return {"config": config, "geometry": geometry_summary, "audit": audit, "manifest": manifest}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs" / "polycrystal_w1_rve30.json")
    parser.add_argument("--out", type=Path, default=root / "results" / "polycrystal_w1")
    arguments = parser.parse_args()
    config_path = arguments.config if arguments.config.is_absolute() else root / arguments.config
    output_dir = arguments.out if arguments.out.is_absolute() else root / arguments.out
    built = build(root, config_path, output_dir)
    geometry = built["geometry"]
    print(
        json.dumps(
            {
                "rve_id": geometry["rve_id"],
                "elements": geometry["elements"],
                "nodes": geometry["nodes"],
                "grains": geometry["grain_count"],
                "voxels_min_max": [geometry["element_voxels"]["min"], geometry["element_voxels"]["max"]],
                "manifest_artifacts": len(built["manifest"]["artifacts"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

