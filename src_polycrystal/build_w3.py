"""Build W3/M04 displacement decks, boundary checks, figures, and R01 locks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from .w3_displacement import parse_w3_deck, render_displacement_deck, resolve_amplitudes
from .w3_figures import render_loading_paths


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def environment_lock(root: Path) -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "h5py", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()
    requirements = root / "requirements_frozen.txt"
    return {
        "schema_version": "polycrystal_environment_lock_v1",
        "captured_date": "2026-12-27",
        "python": sys.version.split()[0],
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "matplotlib": matplotlib.__version__,
        "numpy_runtime": np.__version__,
        "requirements_frozen": {
            "path": "requirements_frozen.txt",
            "sha256": sha256_file(requirements),
        },
        "git_head_at_capture": head,
        "git_status_was_dirty": bool(status),
        "git_status_lines": status,
        "external_solver": {
            "abaqus": "2024",
            "fortran": "Intel Fortran Classic 2021.13.1",
            "note": "Locally licensed solver is not redistributed; exact evidence is recorded with each validated run."
        },
        "note": "This is a point-in-time local reproduction lock. Existing dirty manuscript changes are recorded as workspace state and are not part of the polycrystal W3 deliverables.",
    }


def _run_state_contract_smoke(root: Path, output_dir: Path) -> dict[str, Any]:
    contract_dir = root / "experiments" / "polycrystal_w3" / "state_ledger_contract"
    compile_command = (
        "call D:\\Intel\\oneAPI\\setvars.bat >nul && "
        "ifort /nologo /standard-semantics /Od /traceback /check:all /libs:dll "
        "..\\..\\polycrystal_w2\\state_ledger\\ip_state_ledger.f90 "
        "ip_state_ledger_w3.f90 test_state_ledger_w3.f90 /exe:state_ledger_w3_smoke.exe"
    )
    compiled = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", compile_command],
        cwd=contract_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if compiled.returncode != 0:
        raise RuntimeError(f"W3 Fortran contract compile failed:\n{compiled.stdout}\n{compiled.stderr}")
    executed = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", "call D:\\Intel\\oneAPI\\setvars.bat >nul && state_ledger_w3_smoke.exe"],
        cwd=contract_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if executed.returncode != 0:
        raise RuntimeError(f"W3 Fortran contract smoke failed:\n{executed.stdout}\n{executed.stderr}")
    output = executed.stdout.replace("\r\n", "\n").strip() + "\n"
    if "ALL_W3_TESTS_PASSED case_groups=5" not in output or "FAIL:" in output:
        raise RuntimeError(f"unexpected W3 Fortran contract output:\n{output}")
    output_path = output_dir / "state_contract_fortran_smoke.txt"
    output_path.write_text(output, encoding="ascii", newline="\n")
    summary = {
        "schema_version": "polycrystal_s02_w3_fortran_contract_smoke_v1",
        "status": "passed",
        "compiler": "Intel Fortran Classic ifort (Windows x64)",
        "compile_flags": ["/standard-semantics", "/Od", "/traceback", "/check:all", "/libs:dll"],
        "compiler_returncode": compiled.returncode,
        "smoke_returncode": executed.returncode,
        "case_groups_passed": 5,
        "pass_lines": [line for line in output.splitlines() if line.startswith("PASS ")],
        "output_text": "results/polycrystal_w3/state_contract_fortran_smoke.txt",
        "output_sha256": sha256_file(output_path),
        "sources": {
            "w2_ledger": "experiments/polycrystal_w2/state_ledger/ip_state_ledger.f90",
            "w2_ledger_sha256": sha256_file(root / "experiments/polycrystal_w2/state_ledger/ip_state_ledger.f90"),
            "w3_extension": "experiments/polycrystal_w3/state_ledger_contract/ip_state_ledger_w3.f90",
            "w3_extension_sha256": sha256_file(contract_dir / "ip_state_ledger_w3.f90"),
            "w3_test": "experiments/polycrystal_w3/state_ledger_contract/test_state_ledger_w3.f90",
            "w3_test_sha256": sha256_file(contract_dir / "test_state_ledger_w3.f90"),
        },
        "scope": "Adds atomic required-key coverage precondition to the project-owned W2 sparse ledger. Missing required keys leave generation, committed state, staged candidates, and active token unchanged. Does not yet implement restart serialization, hash indexing, logging, concurrency, or UMAT integration.",
    }
    _write_json(output_dir / "state_contract_fortran_smoke.json", summary)
    return summary


def build(root: Path, config_path: Path, output_dir: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != "polycrystal_m04_displacement_paths_v1":
        raise ValueError("unsupported W3 displacement-path configuration")
    base_info = config["source"]
    base_path = root / base_info["base_deck"]
    base_sha = sha256_file(base_path)
    if base_sha != base_info["base_deck_sha256"]:
        raise ValueError("W2 base deck hash does not match frozen W3 path source")
    base_text = base_path.read_text(encoding="ascii")
    amplitudes = resolve_amplitudes(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    deck_dir = root / "experiments" / "polycrystal_w3" / "displacement"
    deck_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for raw_path in config["paths"]:
        path = dict(raw_path)
        text, checks = render_displacement_deck(base_text, path, amplitudes)
        relative = Path("experiments/polycrystal_w3/displacement") / f"{path['id']}_RVE030_C12.inp"
        destination = root / relative
        destination.write_bytes(text.encode("ascii"))
        parsed = parse_w3_deck(text)
        if not parsed["step_found"]:
            raise AssertionError(f"{path['id']} has no step")
        if len(parsed["boundaries"]) != len(path["prescriptions"]):
            raise AssertionError(f"{path['id']} boundary line count does not round-trip")
        for name in {str(item["amplitude"]) for item in path["prescriptions"] if item.get("amplitude") is not None}:
            if name.upper() not in parsed["amplitudes"]:
                raise AssertionError(f"{path['id']} amplitude {name} missing in readback")
            definition = next(item for item in config["amplitudes"] if item["name"] == name)
            expected_samples = (
                len(definition["points"])
                if definition["kind"] == "tabular"
                else int(config["common_step"]["amplitude_samples"])
            )
            if len(parsed["amplitudes"][name.upper()]) != expected_samples:
                raise AssertionError(f"{path['id']} amplitude sample count is wrong for {name}")
        expected_boundaries = [
            (
                (str(item["amplitude"]).upper() if item.get("amplitude") is not None else None),
                str(item["set"]).upper(),
                int(item["dof"]),
                int(item["dof"]),
                float(item["value"]),
            )
            for item in path["prescriptions"]
        ]
        if parsed["boundaries"] != expected_boundaries:
            raise AssertionError(f"{path['id']} boundary readback differs from specification")
        checks.update(
            {
                "path_id": path["id"],
                "family": path["family"],
                "time_period": float(path["time_period"]),
                "amplitude_names": sorted(name.upper() for name in parsed["amplitudes"]),
                "boundary_prescription_count": len(expected_boundaries),
                "deck_path": str(relative).replace("\\", "/"),
                "deck_sha256": sha256_file(destination),
                "deck_bytes": destination.stat().st_size,
            }
        )
        records.append(checks)

    resolved = {
        "schema_version": "polycrystal_m04_paths_resolved_v1",
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "config": str(config_path.relative_to(root)).replace("\\", "/"),
        "config_sha256": sha256_file(config_path),
        "base_deck": base_info["base_deck"],
        "base_deck_sha256": base_sha,
        "amplitudes": amplitudes,
        "paths": config["paths"],
        "termination_policy": config["termination_policy"],
        "scope": config["scope"],
        "solver_inputs": records,
    }
    _write_json(output_dir / "m04_path_specs_resolved.json", resolved)
    _write_json(
        output_dir / "m04_boundary_checks.json",
        {
            "schema_version": "polycrystal_m04_boundary_checks_v1",
            "all_paths_passed_python_checks": True,
            "checks": records,
        },
    )
    render_loading_paths(config["paths"], amplitudes, output_dir / "fig_w3_loading_paths")
    lock = environment_lock(root)
    _write_json(output_dir / "environment_lock.json", lock)
    state_contract = _run_state_contract_smoke(root, output_dir)

    input_roles = {
        "configs/polycrystal_w1_scope.json": "frozen_scope",
        "configs/polycrystal_w1_rve30.json": "w1_rve_config",
        "configs/polycrystal_w2_m03_candidates.json": "w2_candidate_matrix_config",
        "configs/polycrystal_w3_m04_displacement_paths.json": "w3_path_config",
        base_info["base_deck"]: "w3_geometry_materials_base",
    }
    for record in records:
        input_roles[record["deck_path"]] = f"w3_solver_input_{record['family']}"
    input_manifest = {
        "schema_version": "polycrystal_input_manifest_v1",
        "inputs": [
            {"path": path, "role": role, "bytes": (root / path).stat().st_size, "sha256": sha256_file(root / path)}
            for path, role in sorted(input_roles.items())
        ],
        "generated_results": [
            {"path": str(path.relative_to(root)).replace("\\", "/"), "sha256": sha256_file(path)}
            for path in sorted(output_dir.glob("m04_*.json"))
        ],
    }
    _write_json(output_dir / "w3_input_manifest.json", input_manifest)

    source_paths = [
        Path("configs/polycrystal_w3_m04_displacement_paths.json"),
        Path("src_polycrystal/w3_displacement.py"),
        Path("src_polycrystal/w3_figures.py"),
        Path("src_polycrystal/build_w3.py"),
        Path("tests/test_polycrystal_w3.py"),
        Path("experiments/polycrystal_w3/state_ledger_contract/ip_state_ledger_w3.f90"),
        Path("experiments/polycrystal_w3/state_ledger_contract/test_state_ledger_w3.f90"),
    ]
    result_names = [
        "m04_path_specs_resolved.json",
        "m04_boundary_checks.json",
        "fig_w3_loading_paths.png",
        "fig_w3_loading_paths.pdf",
        "environment_lock.json",
        "w3_input_manifest.json",
        "state_contract_fortran_smoke.json",
        "state_contract_fortran_smoke.txt",
    ]
    paths = [(root / path).resolve() for path in source_paths]
    paths.extend((root / record["deck_path"]).resolve() for record in records)
    paths.extend((output_dir / name).resolve() for name in result_names)
    optional_summary = (output_dir / "abaqus_w3_solver_summary.json").resolve()
    if optional_summary.exists():
        paths.append(optional_summary)
    unique = sorted(set(paths), key=lambda item: str(item.relative_to(root)).replace("\\", "/"))
    manifest = {
        "schema_version": "polycrystal_w3_manifest_v1",
        "artifacts": [
            {"path": str(path.relative_to(root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in unique
        ],
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    _write_json(output_dir / "w3_artifact_manifest.json", manifest)
    return {"resolved": resolved, "checks": records, "manifest": manifest, "environment": lock, "state_contract": state_contract}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs" / "polycrystal_w3_m04_displacement_paths.json")
    parser.add_argument("--out", type=Path, default=root / "results" / "polycrystal_w3")
    args = parser.parse_args()
    config = args.config if args.config.is_absolute() else root / args.config
    output = args.out if args.out.is_absolute() else root / args.out
    built = build(root, config, output)
    print(json.dumps({"protocol_id": built["resolved"]["protocol_id"], "paths": len(built["checks"]), "manifest_artifacts": len(built["manifest"]["artifacts"])}))


if __name__ == "__main__":
    main()

