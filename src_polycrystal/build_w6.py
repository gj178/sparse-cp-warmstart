"""Build W6 uniaxial multi-mesh and independent-RVE validation inputs."""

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
from .w4_periodic import parse_periodic_deck, render_periodic_deck


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path) -> dict[str, Any]:
    out = root / "results" / "polycrystal_w6"
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "configs" / "polycrystal_w6_uniaxial_validation.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    proto = json.loads((root / "configs" / "polycrystal_w5_uniaxial_periodic.json").read_text(encoding="utf-8"))
    amps = resolve_amplitudes(proto)
    base_path_spec = next(item for item in proto["paths"] if item["id"] == cfg["protocol_path"])
    records = []
    for item in cfg["mesh_cases"]:
        if item.get("reuse_existing_result"):
            records.append({"case_type": "mesh_existing", **item, "reuse_existing_result_sha256": sha(root / item["reuse_existing_result"])})
            continue
        path = dict(base_path_spec)
        path["resolution"] = int(item["resolution"])
        base = root / item["base_deck"]
        text, topology = render_periodic_deck(base.read_text(encoding="ascii"), path, amps)
        dest = root / "experiments" / "polycrystal_w6" / "uniaxial_mesh" / f"PC-W6-UNI-RVE030-{item['level'].upper()}{item['resolution']}.inp"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(text.encode("ascii"))
        parsed = parse_periodic_deck(text)
        if len(parsed["macro_boundaries"]) != 4:
            raise AssertionError("uniaxial mesh readback mismatch")
        records.append({"case_type": "mesh", **item, "deck_path": str(dest.relative_to(root)).replace("\\", "/"), "deck_sha256": sha(dest), "equations": parsed["equations"], **topology})
    for item in cfg["independent_cases"]:
        base = root / item["base_deck"]
        if item["case_id"] == "IND-I1-C12":
            if not base.is_file():
                raise FileNotFoundError("W5 independent base replica missing")
            recorded = json.loads((root / "results" / "polycrystal_w5" / "w5_sweep_inputs.json").read_text(encoding="utf-8"))
            expected = next(row["base_deck_sha256"] for row in recorded["checks"] if row["case_id"] == "IND-RVE030-I1-C12")
            if sha(base) != expected:
                raise ValueError("I1 base hash mismatch")
        else:
            generated = generate_repaired_morphology(30, 12, int(item["morphology_seed"]))
            mesh = build_voxel_mesh(generated.morphology.labels)
            angles = sample_uniform_so3(30, int(item["orientation_seed"]))["angles_deg"]
            base.parent.mkdir(parents=True, exist_ok=True)
            write_abaqus_geometry_deck(base, mesh, angles, rve_id=item["case_id"], morph_seed=int(item["morphology_seed"]), orientation_seed=int(item["orientation_seed"]), material_id=11, orientation_name=f"independent_haar_{item['case_id']}")
        path = dict(base_path_spec)
        path["resolution"] = 12
        text, topology = render_periodic_deck(base.read_text(encoding="ascii"), path, amps)
        dest = root / "experiments" / "polycrystal_w6" / "independent" / f"PC-W6-{item['case_id']}_W5_UNIAXIAL_TENSION.inp"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(text.encode("ascii"))
        parsed = parse_periodic_deck(text)
        if len(parsed["macro_boundaries"]) != 4 or parsed["equations"] != 1407:
            raise AssertionError("independent uniaxial readback mismatch")
        records.append({"case_type": "independent", **item, "base_deck_sha256": sha(base), "deck_path": str(dest.relative_to(root)).replace("\\", "/"), "deck_sha256": sha(dest), "equations": parsed["equations"], "free_macro_dofs": proto["paths"][0]["free_macro_dofs"]})
    payload = {"schema_version": "polycrystal_w6_validation_inputs_v1", "study_id": cfg["study_id"], "config_sha256": sha(cfg_path), "records": records}
    (out / "w6_validation_inputs.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    sources = [
        "configs/polycrystal_w6_uniaxial_validation.json",
        "configs/polycrystal_w6_uniaxial_gate_proposal.json",
        "src_polycrystal/build_w6.py",
        "src_polycrystal/build_instrumented_source_w6.py",
        "src_polycrystal/analyze_w6_instrumentation.py",
        "src_polycrystal/analyze_w6_validation.py",
        "src_polycrystal/w6_design.py",
        "src_polycrystal/evaluate_w6_gate.py",
        "experiments/polycrystal_w6/instrumentation/w6_iter_logger.inc",
        "tests/test_polycrystal_w6.py",
    ]
    artifacts = [
        "results/polycrystal_w6/instrumented_source_v2_manifest.json",
        "results/polycrystal_w6/w6_validation_inputs.json",
        "results/polycrystal_w5/uniaxial_tension_odb.json",
        "results/polycrystal_w6/uniaxial_medium30_odb.json",
        "results/polycrystal_w6/uniaxial_fine30_odb.json",
        "results/polycrystal_w6/uniaxial_ind_i1_odb.json",
        "results/polycrystal_w6/uniaxial_ind_i2_odb.json",
        "results/polycrystal_w6/uniaxial_ind_i3_odb.json",
        "results/polycrystal_w6/uniaxial_tension_v2_odb.json",
        "results/polycrystal_w6/uniaxial_validation_analysis.json",
        "results/polycrystal_w6/w6_iter_log_v2.csv.gz",
        "results/polycrystal_w6/w6_accept_events.csv",
        "results/polycrystal_w6/w6_iter_by_increment_status.csv",
        "results/polycrystal_w6/w6_instrumentation_analysis.json",
        "results/polycrystal_w6/r3_pilot_variance_design.json",
        "results/polycrystal_w6/m06_candidate_pool_manifest.json",
        "results/polycrystal_w6/m06_candidate_pool_manifest.csv",
        "results/polycrystal_w6/r2_uniaxial_gate_review_packet.json",
    ]
    paths = [root / path for path in sources + artifacts]
    for rec in records:
        if "deck_path" in rec:
            paths.append(root / rec["deck_path"])
        elif rec.get("reuse_existing_result"):
            paths.append(root / "experiments/polycrystal_w45/periodic/W45_PBC_TENSION_RVE030_C12.inp")
        if rec.get("case_type") == "independent" and rec["case_id"] != "IND-I1-C12":
            paths.append(root / rec["base_deck"])
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"W6 evidence missing before manifest: {missing}")
    unique = sorted({p.resolve() for p in paths}, key=lambda p: str(p.relative_to(root)).replace("\\", "/"))
    manifest = {"schema_version": "polycrystal_w6_manifest_v1", "artifacts": [{"path": str(p.relative_to(root)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)} for p in unique], "runtime": {"python": sys.version.split()[0]}}
    (out / "w6_artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {**payload, "manifest_artifacts": len(manifest["artifacts"])}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(build(root)))

