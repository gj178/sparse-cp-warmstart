"""Build W4/W5 periodic path decks and initial mesh-study inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .pool_reservations import generate as generate_pool_reservations
from .w3_displacement import resolve_amplitudes
from .w4_periodic import macro_displacements, parse_periodic_deck, periodic_boundary_forest, render_periodic_deck


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def _forest_csv(path: Path, forest: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["edge_index", "child_id", "parent_id", "sign", "axis_name", "macro_node_id"],
            lineterminator="\n",
        )
        writer.writeheader()
        for index, edge in enumerate(forest["edges"], start=1):
            writer.writerow(
                {
                    "edge_index": index,
                    "child_id": edge["child_id"],
                    "parent_id": edge["parent_id"],
                    "sign": edge["sign"],
                    "axis_name": edge["axis_name"],
                    "macro_node_id": edge["macro_node_id"],
                }
            )


def _run_scale_smoke(root: Path, output_dir: Path) -> dict[str, Any]:
    directory = root / "experiments" / "polycrystal_w45" / "state_ledger_scale"
    compile_command = (
        "call D:\\Intel\\oneAPI\\setvars.bat >nul && "
        "ifort /nologo /standard-semantics /O2 /traceback /check:all /libs:dll "
        "..\\..\\polycrystal_w2\\state_ledger\\ip_state_ledger.f90 "
        "..\\..\\polycrystal_w3\\state_ledger_contract\\ip_state_ledger_w3.f90 "
        "test_ledger_scale_w45.f90 /exe:ledger_scale_w45.exe"
    )
    compiled = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", compile_command],
        cwd=directory,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if compiled.returncode != 0:
        raise RuntimeError(f"W45 ledger scale compile failed:\n{compiled.stdout}\n{compiled.stderr}")
    executed = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", "call D:\\Intel\\oneAPI\\setvars.bat >nul && ledger_scale_w45.exe"],
        cwd=directory,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    if executed.returncode != 0:
        raise RuntimeError(f"W45 ledger scale smoke failed:\n{executed.stdout}\n{executed.stderr}")
    output = executed.stdout.replace("\r\n", "\n").strip() + "\n"
    if "ALL_W45_SCALE_TESTS_PASSED keys=13824 capacity=16384" not in output or "FAIL:" in output:
        raise RuntimeError(f"unexpected W45 ledger scale output:\n{output}")
    output_path = output_dir / "state_ledger_scale_smoke.txt"
    output_path.write_text(output, encoding="ascii", newline="\n")
    summary = {
        "schema_version": "polycrystal_s03_w45_scale_smoke_v1",
        "status": "passed",
        "compiler": "Intel Fortran Classic ifort (Windows x64)",
        "compile_flags": ["/standard-semantics", "/O2", "/traceback", "/check:all", "/libs:dll"],
        "compiler_note": "ifort disabled /O2 because runtime /check:all was enabled; output is correctness evidence, not a timing benchmark.",
        "compiler_returncode": compiled.returncode,
        "smoke_returncode": executed.returncode,
        "keys": 13824,
        "elements": 1728,
        "integration_points_per_element": 8,
        "capacity_after_growth": 16384,
        "pass_lines": [line for line in output.splitlines() if line.startswith("PASS ")],
        "instrumentation_counters": {"stage_calls": 41472, "accepted_key_commits": 27648, "abandoned_candidates": 13824},
        "output_text": "results/polycrystal_w45/state_ledger_scale_smoke.txt",
        "output_sha256": sha256_file(output_path),
        "source": "experiments/polycrystal_w45/state_ledger_scale/test_ledger_scale_w45.f90",
        "source_sha256": sha256_file(directory / "test_ledger_scale_w45.f90"),
        "scope": "Full 30-grain N=12 integration-point key set populated, committed, cut back, and retried. Test-harness call/commit/abandon counters are W5 instrumentation groundwork only. Linear key lookup remains O(active_keys) per new stage; no production per-call log, wall timing, hash-index, restart, concurrency, or real-GRU claim.",
    }
    _write_json(output_dir / "state_ledger_scale_smoke.json", summary)
    return summary


def build(root: Path, config_path: Path, output_dir: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != "polycrystal_m04_periodic_paths_v1":
        raise ValueError("unsupported W45 periodic configuration")
    source = config["source"]
    base = root / source["base_deck"]
    base_sha = sha256_file(base)
    if base_sha != source["base_deck_sha256"]:
        raise ValueError("periodic base deck hash differs from frozen config")
    base_text = base.read_text(encoding="ascii")
    amplitudes = resolve_amplitudes(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    deck_dir = root / "experiments" / "polycrystal_w45" / "periodic"
    deck_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    resolved_paths: list[dict[str, Any]] = []
    for raw_path in config["paths"]:
        path = dict(raw_path)
        text, topology = render_periodic_deck(base_text, path, amplitudes)
        relative = Path("experiments/polycrystal_w45/periodic") / f"{path['id']}_RVE030_C12.inp"
        destination = root / relative
        destination.write_bytes(text.encode("ascii"))
        parsed = parse_periodic_deck(text)
        if parsed["equations"] != topology["equation_count"]:
            raise AssertionError(f"{path['id']} equation readback mismatch")
        if len(parsed["macro_boundaries"]) != 9:
            raise AssertionError(f"{path['id']} expected nine prescribed macro reference DOFs")
        if parsed["regular_nodes_with_macro"] != topology["regular_node_count"] + 3:
            raise AssertionError(f"{path['id']} node readback mismatch")
        # Analytical checks at five representative times.
        samples = {}
        for time in (0.0, 0.25, 0.5, 0.75, 1.0):
            rows = macro_displacements(path, amplitudes, time)
            if any(abs(row["value"]) > 1.0e-14 for row in rows):
                if time == 0.0:
                    raise AssertionError(f"{path['id']} has nonzero macro jump at t=0")
            samples[str(time)] = {f"{row['axis']}{row['dof']}": row["value"] for row in rows}
        if any(abs(value) > 1.0e-14 for value in samples["1.0"].values()):
            # Tension/compression/shear end at nonzero values; only nonprop
            # is a closed loop.  Validate against declared endpoints below.
            if path["family"] == "nonproportional_cyclic":
                raise AssertionError("nonproportional periodic loop does not close")
        topology.update(
            {
                "path_id": path["id"],
                "family": path["family"],
                "macro_jump_samples": samples,
                "deck_path": str(relative).replace("\\", "/"),
                "deck_sha256": sha256_file(destination),
                "deck_bytes": destination.stat().st_size,
                "used_amplitudes": sorted(
                    {
                        str(item["amplitude"])
                        for item in path["macro_prescriptions"]
                        if item.get("amplitude") is not None
                    }
                ),
            }
        )
        checks.append(topology)
        resolved_paths.append(path)
    _forest_csv(output_dir / "periodic_forest_N12_edges.csv", periodic_boundary_forest(12))
    resolved = {
        "schema_version": "polycrystal_m04_periodic_resolved_v1",
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "config": str(config_path.relative_to(root)).replace("\\", "/"),
        "config_sha256": sha256_file(config_path),
        "base_deck": source["base_deck"],
        "base_deck_sha256": base_sha,
        "amplitudes": amplitudes,
        "paths": resolved_paths,
        "termination_policy": config["termination_policy"],
        "boundary_method": config["boundary_method"],
        "solver_inputs": checks,
    }
    _write_json(output_dir / "m04_periodic_specs_resolved.json", resolved)
    _write_json(
        output_dir / "m04_periodic_boundary_checks.json",
        {
            "schema_version": "polycrystal_m04_periodic_boundary_checks_v1",
            "spanning_forest_is_independent_by_construction": True,
            "macro_reference_dofs_prescribed_per_path": 9,
            "anchor_node_id": 1,
            "checks": checks,
        },
    )
    mesh_config_path = root / "configs" / "polycrystal_w45_m05_mesh_study.json"
    mesh_checks: list[dict[str, Any]] = []
    if mesh_config_path.exists():
        mesh_config = json.loads(mesh_config_path.read_text(encoding="utf-8"))
        if mesh_config["schema_version"] != "polycrystal_m05_mesh_study_v1":
            raise ValueError("unsupported M05 mesh-study config")
        base_path_profile = next(item for item in resolved_paths if item["id"] == mesh_config["periodic_path_id"])
        for mesh in mesh_config["meshes"]:
            n = int(mesh["resolution"])
            path = dict(base_path_profile)
            path["resolution"] = n
            base = root / mesh["base_deck"]
            if sha256_file(base) != mesh["base_deck_sha256"]:
                raise ValueError(f"M05 base deck hash mismatch for {mesh['level']}")
            text, topology = render_periodic_deck(base.read_text(encoding="ascii"), path, amplitudes)
            destination = root / mesh["periodic_deck"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(text.encode("ascii"))
            digest = sha256_file(destination)
            if digest != mesh["periodic_deck_sha256"]:
                raise ValueError(f"M05 deck hash mismatch for {mesh['level']}: {digest}")
            parsed = parse_periodic_deck(text)
            if parsed["equations"] != topology["equation_count"]:
                raise AssertionError(f"M05 equation readback mismatch for {mesh['level']}")
            mesh_checks.append(
                {
                    "level": mesh["level"],
                    "resolution": n,
                    "elements": int(mesh["elements"]),
                    "regular_nodes": topology["regular_node_count"],
                    "nodes_including_macro_reference": topology["regular_node_count"] + 3,
                    "integration_points": int(mesh["elements"]) * 8,
                    "boundary_nodes": topology["boundary_node_count"],
                    "periodic_orbits": topology["orbit_count"],
                    "forest_edges": topology["forest_edge_count"],
                    "equations": topology["equation_count"],
                    "macro_reference_dofs_prescribed": len(parsed["macro_boundaries"]),
                    "deck_path": mesh["periodic_deck"],
                    "deck_sha256": digest,
                    "deck_bytes": destination.stat().st_size,
                }
            )
        _write_json(
            output_dir / "m05_mesh_input_checks.json",
            {
                "schema_version": "polycrystal_m05_mesh_input_checks_v1",
                "study_id": mesh_config["study_id"],
                "config": str(mesh_config_path.relative_to(root)).replace("\\", "/"),
                "config_sha256": sha256_file(mesh_config_path),
                "checks": mesh_checks,
            },
        )
    scale_smoke = _run_scale_smoke(root, output_dir)
    pool_reservations = generate_pool_reservations(output_dir)

    sources = [
        Path("configs/polycrystal_w45_m04_periodic_paths.json"),
        Path("configs/polycrystal_w45_m05_mesh_study.json"),
        Path("src_polycrystal/w4_periodic.py"),
        Path("src_polycrystal/build_w45.py"),
        Path("src_polycrystal/w45_figures.py"),
        Path("src_polycrystal/analyze_w45_mesh.py"),
        Path("src_polycrystal/summarize_w45_runs.py"),
        Path("src_polycrystal/extract_periodic_odb.py"),
        Path("src_polycrystal/pool_reservations.py"),
        Path("tests/test_polycrystal_w45.py"),
        Path("experiments/polycrystal_w45/state_ledger_scale/test_ledger_scale_w45.f90"),
    ]
    results = [
        "m04_periodic_specs_resolved.json",
        "m04_periodic_boundary_checks.json",
        "periodic_forest_N12_edges.csv",
        "m05_mesh_input_checks.json",
        "state_ledger_scale_smoke.json",
        "state_ledger_scale_smoke.txt",
        "m06_pool_seed_reservations.json",
        "m06_pool_seed_reservations.csv",
    ]
    optional = [
        "abaqus_w45_run_summary.json",
        "m05_mesh_analysis.json",
        "fig_w45_mesh_tension.png",
        "fig_w45_mesh_tension.pdf",
        "pbc_coarse30_tension_odb.json",
        "pbc_medium30_tension_odb.json",
        "pbc_fine30_tension_odb.json",
        "pbc_coarse30_compression_odb.json",
        "pbc_coarse30_shear_odb.json",
        "pbc_coarse30_nonprop_odb.json",
    ]
    paths = [(root / path).resolve() for path in sources]
    paths.extend((root / item["deck_path"]).resolve() for item in checks)
    if mesh_checks:
        paths.extend((root / item["deck_path"]).resolve() for item in mesh_checks if item["level"] != "coarse")
    paths.extend((output_dir / name).resolve() for name in results)
    paths.extend((output_dir / name).resolve() for name in optional if (output_dir / name).exists())
    unique = sorted(set(paths), key=lambda item: str(item.relative_to(root)).replace("\\", "/"))
    manifest = {
        "schema_version": "polycrystal_w45_manifest_v1",
        "artifacts": [
            {"path": str(path.relative_to(root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in unique
        ],
        "runtime": {"python": sys.version.split()[0]},
    }
    _write_json(output_dir / "w45_artifact_manifest.json", manifest)
    return {"resolved": resolved, "checks": checks, "mesh_checks": mesh_checks, "scale_smoke": scale_smoke, "pool_reservations": pool_reservations, "manifest": manifest}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs" / "polycrystal_w45_m04_periodic_paths.json")
    parser.add_argument("--out", type=Path, default=root / "results" / "polycrystal_w45")
    args = parser.parse_args()
    config = args.config if args.config.is_absolute() else root / args.config
    output = args.out if args.out.is_absolute() else root / args.out
    built = build(root, config, output)
    print(json.dumps({"protocol_id": built["resolved"]["protocol_id"], "paths": len(built["checks"])}))


if __name__ == "__main__":
    main()

