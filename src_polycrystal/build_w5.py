"""Build W5 uniaxial-macro-stress, patch-test, and grain/RVE sweep inputs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .abaqus_export import build_voxel_mesh, write_abaqus_geometry_deck
from .candidate_matrix import generate_repaired_morphology
from .orientations import sample_uniform_so3
from .w3_displacement import resolve_amplitudes
from .w4_periodic import parse_periodic_deck, periodic_boundary_forest, render_periodic_deck


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def _identity_materials(base_text: str) -> tuple[str, int]:
    lines = base_text.splitlines()
    in_props = False
    changed = 0
    for index, raw in enumerate(lines):
        low = raw.strip().lower()
        if low.startswith("*user material"):
            in_props = True
            continue
        if in_props and raw.strip() and not raw.strip().startswith("**"):
            fields = [item.strip() for item in raw.split(",") if item.strip()]
            if len(fields) == 6 and abs(float(fields[4]) - 11.0) < 1e-12:
                lines[index] = f"0.0, 0.0, 0.0, {fields[3]}, 11.0, 0.0"
                changed += 1
            in_props = False
    if changed != 30:
        raise AssertionError(f"expected 30 material tables, overrode {changed}")
    return "\n".join(lines) + "\n", changed


def build(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w5"
    out.mkdir(parents=True, exist_ok=True)
    # 1. Full uniaxial macro-stress decks.
    uni_cfg_path = root / "configs" / "polycrystal_w5_uniaxial_periodic.json"
    uni = json.loads(uni_cfg_path.read_text(encoding="utf-8"))
    base = root / uni["source_base_deck"]
    if sha256(base) != uni["source_base_deck_sha256"]:
        raise ValueError("uniaxial base hash mismatch")
    amplitudes = resolve_amplitudes(uni)
    uni_dir = root / "experiments" / "polycrystal_w5" / "uniaxial"
    uni_dir.mkdir(parents=True, exist_ok=True)
    uni_checks = []
    for path in uni["paths"]:
        text, topology = render_periodic_deck(base.read_text(encoding="ascii"), path, amplitudes)
        destination = uni_dir / f"{path['id']}_RVE030_C12.inp"
        destination.write_bytes(text.encode("ascii"))
        parsed = parse_periodic_deck(text)
        prescribed = len(uni["condition"]["prescribed_macro_dofs"])
        if len(parsed["macro_boundaries"]) != prescribed or topology["equation_count"] != 1407:
            raise AssertionError("uniaxial deck readback mismatch")
        topology.update({"deck_path": str(destination.relative_to(root)).replace("\\", "/"), "deck_sha256": sha256(destination), "deck_bytes": destination.stat().st_size})
        uni_checks.append(topology)
    _write_json(
        out / "w5_uniaxial_specs_resolved.json",
        {"schema_version": "polycrystal_w5_uniaxial_specs_v1", "protocol_id": uni["protocol_id"], "condition": uni["condition"], "amplitudes": amplitudes, "paths": uni["paths"], "solver_inputs": uni_checks},
    )

    # 2. Homogeneous cubic-elastic patch deck with common orientation.
    patch_cfg_path = root / "configs" / "polycrystal_w5_elastic_patch.json"
    patch_cfg = json.loads(patch_cfg_path.read_text(encoding="utf-8"))
    patch_base_path = root / patch_cfg["base_deck"]
    identity, overridden = _identity_materials(patch_base_path.read_text(encoding="ascii"))
    patch_path = {
        "id": "W5_PBC_ELASTIC_PATCH",
        "family": "homogeneous_elastic_patch",
        "step_name": "W5_PBC_ELASTIC_PATCH",
        "time_period": 1.0,
        "resolution": 12,
        "description": "Uniform cube orientation small-strain combined normal/shear macro-gradient patch.",
        "common_step": {"max_increments": 10, "initial_increment": 1.0, "minimum_increment": 1e-6, "maximum_increment": 1.0},
        "macro_prescriptions": [
            {"axis": "X", "dof": 1, "value": patch_cfg["applied_macro_displacement_gradient"]["Hxx"], "amplitude": "W5P_RAMP"},
            {"axis": "Y", "dof": 1, "value": patch_cfg["applied_macro_displacement_gradient"]["Hxy"], "amplitude": "W5P_RAMP"},
        ],
        "history_sets": [{"set": "W45_MACRO_X", "components": "U1, RF1"}, {"set": "W45_MACRO_Y", "components": "U1, RF1"}],
    }
    patch_amp = {"W5P_RAMP": {"name": "W5P_RAMP", "definition": {"name": "W5P_RAMP", "kind": "tabular", "points": [[0.0, 0.0], [1.0, 1.0]]}, "points": [[0.0, 0.0], [1.0, 1.0]]}}
    patch_text, patch_topology = render_periodic_deck(identity, patch_path, patch_amp)
    patch_dir = root / "experiments" / "polycrystal_w5" / "patch"
    patch_dir.mkdir(parents=True, exist_ok=True)
    patch_deck = patch_dir / "W5_PBC_ELASTIC_PATCH_CUBE_C12.inp"
    patch_deck.write_bytes(patch_text.encode("ascii"))
    _write_json(
        out / "patch_specs_resolved.json",
        {"schema_version": "polycrystal_w5_patch_specs_resolved_v1", "study_id": patch_cfg["study_id"], "amplitudes": patch_amp, "paths": [patch_path], "solver_input": {**patch_topology, "deck_path": str(patch_deck.relative_to(root)).replace("\\", "/"), "deck_sha256": sha256(patch_deck), "identity_material_tables": overridden}},
    )

    # 3. Grain-count and independent-RVE sweep inputs under identical W45 stress path.
    sweep_cfg_path = root / "configs" / "polycrystal_w5_grain_and_rve_sweep.json"
    sweep_cfg = json.loads(sweep_cfg_path.read_text(encoding="utf-8"))
    w45 = json.loads((root / "results" / "polycrystal_w45" / "m04_periodic_specs_resolved.json").read_text(encoding="utf-8"))
    tension_path = dict(next(item for item in w45["paths"] if item["id"] == "W45_PBC_TENSION"))
    sweep_checks = []
    for case in sweep_cfg["cases"]:
        if case.get("reuse_existing"):
            existing = root / "experiments" / "polycrystal_w45" / "periodic" / "W45_PBC_TENSION_RVE030_C12.inp"
            sweep_checks.append({"case_id": case["case_id"], "reused_existing": True, "deck_path": str(existing.relative_to(root)).replace("\\", "/"), "deck_sha256": sha256(existing)})
            continue
        if case["role"] == "independent_30_replicate":
            grained = generate_repaired_morphology(30, 12, int(case["morphology_seed"]))
            mesh = build_voxel_mesh(grained.morphology.labels)
            angles = sample_uniform_so3(30, int(case["orientation_seed"]))["angles_deg"]
            base_path = root / case["base_deck"]
            base_path.parent.mkdir(parents=True, exist_ok=True)
            write_abaqus_geometry_deck(base_path, mesh, angles, rve_id="PC-W5-IND-RVE030-I1", morph_seed=int(case["morphology_seed"]), orientation_seed=int(case["orientation_seed"]), material_id=11, orientation_name="independent_haar_I1")
            base_hash = sha256(base_path)
        else:
            base_path = root / case["base_deck"]
            base_hash = sha256(base_path)
            if base_hash != case["base_deck_sha256"]:
                raise ValueError(f"sweep base hash mismatch {case['case_id']}")
        path = dict(tension_path)
        path["resolution"] = 12
        text, topology = render_periodic_deck(base_path.read_text(encoding="ascii"), path, w45["amplitudes"])
        dest = root / "experiments" / "polycrystal_w5" / "sweep" / f"{case['case_id']}_W45_PBC_TENSION.inp"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(text.encode("ascii"))
        parsed = parse_periodic_deck(text)
        if parsed["equations"] != 1407 or len(parsed["macro_boundaries"]) != 9:
            raise AssertionError("sweep deck readback mismatch")
        sweep_checks.append({"case_id": case["case_id"], "grain_count": case["grain_count"], "role": case["role"], "base_deck": str(base_path.relative_to(root)).replace("\\", "/"), "base_deck_sha256": base_hash, "deck_path": str(dest.relative_to(root)).replace("\\", "/"), "deck_sha256": sha256(dest), "equations": parsed["equations"]})
    _write_json(
        out / "w5_sweep_inputs.json",
        {"schema_version": "polycrystal_w5_sweep_inputs_v1", "study_id": sweep_cfg["study_id"], "config_sha256": sha256(sweep_cfg_path), "checks": sweep_checks},
    )
    sources = [
        "configs/polycrystal_w5_uniaxial_periodic.json",
        "configs/polycrystal_w5_elastic_patch.json",
        "configs/polycrystal_w5_grain_and_rve_sweep.json",
        "configs/polycrystal_w5_convergence_gate_proposal.json",
        "src_polycrystal/build_w5.py",
        "src_polycrystal/build_instrumented_source.py",
        "src_polycrystal/analyze_w5_patch.py",
        "src_polycrystal/analyze_w5_iter_log.py",
        "src_polycrystal/analyze_w5_sweep.py",
        "src_polycrystal/evaluate_convergence_gate.py",
        "src_polycrystal/extract_periodic_odb.py",
        "src_polycrystal/w4_periodic.py",
        "experiments/polycrystal_w5/instrumentation/w5_iter_logger.inc",
        "tests/test_polycrystal_w5.py",
    ]
    artifacts = [
        "results/polycrystal_w5/instrumented_source_manifest.json",
        "results/polycrystal_w5/w5_uniaxial_specs_resolved.json",
        "results/polycrystal_w5/patch_specs_resolved.json",
        "results/polycrystal_w5/patch_odb_summary.json",
        "results/polycrystal_w5/patch_test_result.json",
        "results/polycrystal_w5/uniaxial_tension_odb.json",
        "results/polycrystal_w5/uniaxial_compression_odb.json",
        "results/polycrystal_w5/uniaxial_tension_instrumented_odb.json",
        "results/polycrystal_w5/w5_sweep_inputs.json",
        "results/polycrystal_w5/sweep_gc060_odb.json",
        "results/polycrystal_w5/sweep_gc100_odb.json",
        "results/polycrystal_w5/sweep_ind030_odb.json",
        "results/polycrystal_w5/grain_independent_rve_analysis.json",
        "results/polycrystal_w5/w5_iter_log.csv.gz",
        "results/polycrystal_w5/w5_iter_log_by_increment.csv",
        "results/polycrystal_w5/w5_iter_log_by_key.csv",
        "results/polycrystal_w5/w5_iter_log_summary.json",
        "results/polycrystal_w5/convergence_gate_evaluation.json",
    ]
    paths = [root / path for path in sources + artifacts]
    paths.extend(root / check["deck_path"] for check in uni_checks)
    paths.append(patch_deck)
    for check in sweep_checks:
        paths.append(root / check["deck_path"])
        if "base_deck" in check:
            paths.append(root / check["base_deck"])
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"W5 evidence files missing before manifest: {missing}")
    unique = sorted({path.resolve() for path in paths}, key=lambda path: str(path.relative_to(root)).replace("\\", "/"))
    manifest = {
        "schema_version": "polycrystal_w5_manifest_v1",
        "artifacts": [{"path": str(path.relative_to(root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in unique],
        "runtime": {"python": sys.version.split()[0]},
    }
    _write_json(out / "w5_artifact_manifest.json", manifest)
    return {"uniaxial": uni_checks, "patch": patch_topology, "sweep": sweep_checks, "manifest_artifacts": len(manifest["artifacts"])}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(build(root)))

