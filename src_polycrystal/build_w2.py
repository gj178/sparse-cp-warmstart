"""Build the reproducible W2 candidate matrix, state trace, and Fortran smoke."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from .abaqus_export import build_voxel_mesh, parse_generated_deck, write_abaqus_geometry_deck
from .candidate_matrix import generate_repaired_morphology
from .orientations import orientation_diagnostics, sample_uniform_so3
from .rve import interface_statistics
from .state_machine import ReferenceStateMachine, StateKey
from .w2_figures import render_candidate_matrix


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _state_machine_demo() -> dict[str, Any]:
    machine = ReferenceStateMachine("w2-s02-reference-demo-nh2", (0.0, 0.0))
    key_a = StateKey("demo-trajectory", 1001, 8)
    key_b = StateKey("demo-trajectory", 5000, 3)
    attempt = machine.begin_attempt(step=1, increment=1, label="accepted_observation")
    machine.evaluate(attempt.token, key_a, lambda base: (base[0] + 1.0, base[1] + 2.0))
    machine.evaluate(attempt.token, key_b, lambda base: (10.0, 20.0))
    machine.accept_attempt(attempt.token, required_keys=[key_a, key_b])
    rejected = machine.begin_attempt(step=1, increment=2, label="cutback_demo")
    machine.evaluate(rejected.token, key_a, lambda base: (999.0, 999.0))
    machine.abandon_attempt(rejected.token, reason="cutback_requested")
    bad = machine.begin_attempt(step=1, increment=2, label="invalid_latest_call_demo")
    machine.evaluate(bad.token, key_a, lambda base: (base[0] + 3.0, base[1] + 4.0))
    machine.stage_invalid(bad.token, key_a, "synthetic nonfinite trial")
    machine.evaluate(bad.token, key_b, lambda base: (base[0] + 1.0, base[1] + 2.0))
    quarantine_receipt = machine.accept_attempt(bad.token, required_keys=[key_a, key_b])
    return {
        "scenario": "accept two keys; abandon cutback; latest invalid call quarantines only key_a; healthy key_b commits",
        "final_committed_key_b": list(machine.committed(key_b).payload),
        "final_committed_key_b_generation": machine.committed(key_b).epoch.accepted_generation,
        "quarantined_keys_after_accept": [str(key) for key in machine.quarantined_keys()],
        "quarantine_receipt": {
            "attempt_token": quarantine_receipt.attempt_token,
            "accepted_generation": quarantine_receipt.accepted_generation,
            "committed_keys": [str(key) for key in quarantine_receipt.committed_keys],
            "quarantined_keys": [str(key) for key in quarantine_receipt.quarantined_keys],
        },
        "metrics": machine.metrics(),
        "events": machine.events(),
    }


def _run_fortran_smoke(root: Path, output_dir: Path) -> dict[str, Any]:
    ledger_dir = root / "experiments" / "polycrystal_w2" / "state_ledger"
    ifort_command = (
        "call D:\\Intel\\oneAPI\\setvars.bat >nul && "
        "ifort /nologo /standard-semantics /Od /traceback /check:all /libs:dll "
        "ip_state_ledger.f90 test_state_ledger.f90 /exe:state_ledger_smoke.exe"
    )
    compiled = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", ifort_command],
        cwd=ledger_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if compiled.returncode != 0:
        raise RuntimeError(f"Fortran prototype compile failed:\n{compiled.stdout}\n{compiled.stderr}")
    run_command = "call D:\\Intel\\oneAPI\\setvars.bat >nul && state_ledger_smoke.exe"
    executed = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", run_command],
        cwd=ledger_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if executed.returncode != 0:
        raise RuntimeError(f"Fortran prototype smoke failed:\n{executed.stdout}\n{executed.stderr}")
    output = executed.stdout.replace("\r\n", "\n").strip() + "\n"
    if "ALL_TESTS_PASSED case_groups=5" not in output or "FAIL:" in output:
        raise RuntimeError(f"unexpected Fortran smoke output:\n{output}")
    output_path = output_dir / "state_map_fortran_smoke.txt"
    output_path.write_text(output, encoding="ascii", newline="\n")
    pass_lines = [line for line in output.splitlines() if line.startswith("PASS ")]
    summary = {
        "schema_version": "polycrystal_s03_w2_smoke_v1",
        "status": "passed",
        "compiler": "Intel Fortran Classic ifort (Windows x64), invoked after Intel oneAPI setvars",
        "compile_flags": ["/standard-semantics", "/Od", "/traceback", "/check:all", "/libs:dll"],
        "compiler_returncode": compiled.returncode,
        "smoke_returncode": executed.returncode,
        "case_groups_passed": 5,
        "pass_lines": pass_lines,
        "output_text": "results/polycrystal_w2/state_map_fortran_smoke.txt",
        "output_sha256": sha256_file(output_path),
        "sources": {
            "ledger": "experiments/polycrystal_w2/state_ledger/ip_state_ledger.f90",
            "ledger_sha256": sha256_file(ledger_dir / "ip_state_ledger.f90"),
            "test": "experiments/polycrystal_w2/state_ledger/test_state_ledger.f90",
            "test_sha256": sha256_file(ledger_dir / "test_state_ledger.f90"),
        },
        "scope": "Dynamic sparse-key ledger core. Two elements and two IP identifiers per element are exercised. Production UMAT integration, full required-key coverage, restart serialization, and concurrency remain later S03/S06 work.",
    }
    _write_json(output_dir / "state_map_fortran_smoke.json", summary)
    return summary


def build(root: Path, config_path: Path, output_dir: Path, *, run_fortran: bool = True) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != "polycrystal_m03_candidate_matrix_v1":
        raise ValueError("unsupported M03 matrix configuration")
    output_dir.mkdir(parents=True, exist_ok=True)
    deck_dir = root / "experiments" / "polycrystal_w2" / "candidates"
    deck_dir.mkdir(parents=True, exist_ok=True)
    grain_counts = [int(value) for value in config["morphology"]["grain_counts"]]
    levels = sorted(config["mesh_levels"], key=lambda item: int(item["resolution_per_axis"]))
    master_seed = int(config["morphology"]["master_pcg64_seed"])
    orientation_cfg = config["orientation_reference"]
    orientation_seed = int(orientation_cfg["seed"])

    sites_rows: list[dict[str, Any]] = []
    orientation_rows: list[dict[str, Any]] = []
    orientation_summaries: dict[str, Any] = {}
    for grain_count in grain_counts:
        rng = np.random.Generator(np.random.PCG64(master_seed))
        sites = rng.random((grain_count, 3))
        for grain, (x, y, z) in enumerate(sites, start=1):
            sites_rows.append({"grain_count": grain_count, "grain_id": grain, "site_x": x, "site_y": y, "site_z": z})
        sample = sample_uniform_so3(grain_count, orientation_seed)
        angles = sample["angles_deg"]
        for grain, (phi1, big_phi, phi2) in enumerate(angles, start=1):
            orientation_rows.append(
                {
                    "grain_count": grain_count,
                    "grain_id": grain,
                    "phi1_deg": phi1,
                    "Phi_deg": big_phi,
                    "phi2_deg": phi2,
                }
            )
        diagnostics = orientation_diagnostics(angles)
        diagnostics["seed"] = orientation_seed
        diagnostics["generator"] = orientation_cfg["generator"]
        orientation_summaries[f"rve{grain_count:03d}"] = diagnostics
    _write_csv(
        output_dir / "m03_nucleation_sites.csv",
        ["grain_count", "grain_id", "site_x", "site_y", "site_z"],
        sites_rows,
    )
    _write_csv(
        output_dir / "m03_orientations_uniform_reference.csv",
        ["grain_count", "grain_id", "phi1_deg", "Phi_deg", "phi2_deg"],
        orientation_rows,
    )
    orientation_lookup = {
        grain_count: np.array(
            [[row["phi1_deg"], row["Phi_deg"], row["phi2_deg"]] for row in orientation_rows if row["grain_count"] == grain_count],
            dtype=np.float64,
        )
        for grain_count in grain_counts
    }

    runtime_ref = config["runtime_reference"]
    anchor_elements = int(runtime_ref["elements"])
    cpu_per_element = float(runtime_ref["total_cpu_time_s"]) / anchor_elements
    wall_per_element = float(runtime_ref["wallclock_time_reported_s"]) / anchor_elements
    fixed_oxford = int(config["estimate_policy"]["oxford_startup_ip_count_payload_bytes"])
    code = {"coarse": "C", "medium": "M", "fine": "F"}
    rows: list[dict[str, Any]] = []
    grain_rows: list[dict[str, Any]] = []
    labels_by_candidate: dict[str, np.ndarray] = {}
    for grain_count in grain_counts:
        for level_spec in levels:
            level = str(level_spec["level"])
            resolution = int(level_spec["resolution_per_axis"])
            candidate_id = f"PC-W2-RVE{grain_count:03d}-{code[level]}{resolution}"
            generated = generate_repaired_morphology(grain_count, resolution, master_seed)
            labels = generated.morphology.labels
            labels_by_candidate[candidate_id] = labels
            mesh = build_voxel_mesh(labels)
            final_counts = np.bincount(labels.ravel(), minlength=grain_count)
            raw_counts = np.bincount(generated.raw_labels.ravel(), minlength=grain_count)
            if int(final_counts.sum()) != resolution**3 or int(final_counts.min()) < 1:
                raise AssertionError("candidate grain partition is invalid")
            for grain in range(grain_count):
                grain_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "grain_count": grain_count,
                        "level": level,
                        "resolution": resolution,
                        "grain_id": grain + 1,
                        "raw_voxels": int(raw_counts[grain]),
                        "final_voxels": int(final_counts[grain]),
                        "voxels_changed": int(raw_counts[grain] - final_counts[grain]),
                        "was_modified": int(raw_counts[grain] != final_counts[grain]),
                    }
                )
            relative_deck = Path("experiments/polycrystal_w2/candidates") / f"{candidate_id}_C3D8.inp"
            deck_path = root / relative_deck
            write_abaqus_geometry_deck(
                deck_path,
                mesh,
                orientation_lookup[grain_count],
                rve_id=candidate_id,
                morph_seed=master_seed,
                orientation_seed=orientation_seed,
                material_id=11,
                orientation_name="A_uniform_reference",
            )
            parsed = parse_generated_deck(deck_path)
            if (
                len(parsed["nodes"]) != (resolution + 1) ** 3
                or len(parsed["elements"]) != resolution**3
                or len(parsed["materials"]) != grain_count
            ):
                raise AssertionError(f"independent deck readback failed for {candidate_id}")
            elements = resolution**3
            nodes = (resolution + 1) ** 3
            ips = elements * 8
            interface = interface_statistics(generated.morphology)
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "grain_count": grain_count,
                    "level": level,
                    "resolution": resolution,
                    "elements": elements,
                    "nodes": nodes,
                    "displacement_dofs_assumed_all_free": 3 * nodes,
                    "integration_points_full_c3d8": ips,
                    "mean_voxels_per_grain": elements / grain_count,
                    "voxels_min": int(final_counts.min()),
                    "voxels_max": int(final_counts.max()),
                    "voxels_std_population": float(final_counts.std()),
                    "raw_extra_components": generated.raw_extra_components,
                    "relocation_events": generated.relocation_events,
                    "moved_voxels_cumulative": generated.moved_voxels,
                    "unique_voxels_changed": generated.unique_voxels_changed,
                    "repair_passes": generated.repair_passes,
                    "periodic_boundary_face_fraction": float(interface["grain_boundary_face_fraction"]),
                    "estimated_cpu_s": elements * cpu_per_element,
                    "estimated_wall_s": elements * wall_per_element,
                    "planned_legacy_dense_gru_payload_bytes_est": 152760 + 1108 * ips,
                    "planned_legacy_gated_gru_payload_bytes_est": 152760 + 1208 * ips,
                    "planned_legacy_sparse_payload_bytes_est": 8100 + 220 * ips,
                    "oxford_startup_ip_count_payload_bytes": fixed_oxford,
                    "legacy_ce1000_ci8_predictor_fits": bool(elements <= 1000 and 8 <= 8),
                    "deck_path": str(relative_deck).replace("\\", "/"),
                    "deck_sha256": sha256_file(deck_path),
                    "deck_bytes": deck_path.stat().st_size,
                }
            )

    fields = list(rows[0])
    _write_csv(output_dir / "m03_candidate_matrix.csv", fields, rows)
    _write_csv(
        output_dir / "m03_grain_voxel_statistics.csv",
        ["candidate_id", "grain_count", "level", "resolution", "grain_id", "raw_voxels", "final_voxels", "voxels_changed", "was_modified"],
        grain_rows,
    )
    matrix = {
        "schema_version": "polycrystal_m03_candidate_matrix_result_v1",
        "matrix_id": config["matrix_id"],
        "status": config["status"],
        "config": str(config_path.relative_to(root)).replace("\\", "/"),
        "config_sha256": sha256_file(config_path),
        "algorithm": config["morphology"]["algorithm"],
        "master_pcg64_seed": master_seed,
        "orientation": {
            "id": orientation_cfg["id"],
            "generator": orientation_cfg["generator"],
            "seed": orientation_seed,
            "summaries_by_grain_count": orientation_summaries,
        },
        "candidate_count": len(rows),
        "grain_counts": grain_counts,
        "mesh_levels": [{"level": item["level"], "resolution": int(item["resolution_per_axis"])} for item in levels],
        "rows": rows,
        "estimate_policy": config["estimate_policy"],
        "runtime_reference": runtime_ref,
        "interpretation_limits": [
            "Runtime values are unmeasured baseline-scaled planning estimates, not results from these nine candidates.",
            "All nine candidates exceed the existing ce=1000 predictor capacity; S03 dynamic mapping is required before any neural online run.",
            "Unit-cube coordinates and repaired voxel interfaces are normalized numerical candidates; no physical grain size is asserted.",
            "These are model-only geometry/material decks with a neutral datacheck step. They are not a train/calibration/final split or a convergence-selected cohort."
        ],
    }
    _write_json(output_dir / "m03_candidate_matrix.json", matrix)
    render_candidate_matrix(labels_by_candidate, rows, output_dir / "fig_w2_m03_candidate_matrix")

    demo = _state_machine_demo()
    _write_json(output_dir / "state_machine_walkthrough.json", demo)
    if run_fortran:
        fortran_summary = _run_fortran_smoke(root, output_dir)
    else:
        existing = output_dir / "state_map_fortran_smoke.json"
        if not existing.exists():
            raise FileNotFoundError("Fortran smoke summary missing and --skip-fortran requested")
        fortran_summary = json.loads(existing.read_text(encoding="utf-8"))

    source_paths = [
        Path("configs/polycrystal_w2_m03_candidates.json"),
        Path("configs/polycrystal_w1_scope.json"),
        Path("src_polycrystal/candidate_matrix.py"),
        Path("src_polycrystal/w2_figures.py"),
        Path("src_polycrystal/state_machine.py"),
        Path("src_polycrystal/build_w2.py"),
        Path("experiments/polycrystal_w2/state_ledger/ip_state_ledger.f90"),
        Path("experiments/polycrystal_w2/state_ledger/test_state_ledger.f90"),
        Path("tests/test_polycrystal_w2_state_machine.py"),
    ]
    output_names = [
        "m03_candidate_matrix.csv",
        "m03_candidate_matrix.json",
        "m03_grain_voxel_statistics.csv",
        "m03_nucleation_sites.csv",
        "m03_orientations_uniform_reference.csv",
        "fig_w2_m03_candidate_matrix.png",
        "fig_w2_m03_candidate_matrix.pdf",
        "state_machine_walkthrough.json",
        "state_map_fortran_smoke.txt",
        "state_map_fortran_smoke.json",
    ]
    paths = [(root / path).resolve() for path in source_paths]
    paths.extend((root / row["deck_path"]).resolve() for row in rows)
    paths.extend((output_dir / name).resolve() for name in output_names)
    unique = sorted(set(paths), key=lambda item: str(item.relative_to(root)).replace("\\", "/"))
    manifest = {
        "schema_version": "polycrystal_w2_manifest_v1",
        "artifacts": [
            {
                "path": str(path.relative_to(root)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in unique
        ],
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    _write_json(output_dir / "w2_artifact_manifest.json", manifest)
    return {"matrix": matrix, "fortran": fortran_summary, "manifest": manifest}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs" / "polycrystal_w2_m03_candidates.json")
    parser.add_argument("--out", type=Path, default=root / "results" / "polycrystal_w2")
    parser.add_argument("--skip-fortran", action="store_true")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else root / args.config
    output_dir = args.out if args.out.is_absolute() else root / args.out
    built = build(root, config_path, output_dir, run_fortran=not args.skip_fortran)
    print(
        json.dumps(
            {
                "matrix_id": built["matrix"]["matrix_id"],
                "candidates": built["matrix"]["candidate_count"],
                "fortran_status": built["fortran"]["status"],
                "manifest_artifacts": len(built["manifest"]["artifacts"]),
            }
        )
    )


if __name__ == "__main__":
    main()

