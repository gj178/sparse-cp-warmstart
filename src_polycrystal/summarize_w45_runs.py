"""Summarize local raw Abaqus logs for W4/W5 run evidence."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(root: Path, temp_name: str, job: str, input_path: Path, odb_json: Path) -> dict[str, Any]:
    directory = root / "temp_w45_abaqus" / temp_name
    console = (directory / "console.log").read_text(encoding="utf-8", errors="replace")
    message = (directory / (job + ".msg")).read_text(encoding="utf-8", errors="replace")
    sta = (directory / (job + ".sta")).read_text(encoding="utf-8", errors="replace")
    completed_rows = re.findall(r"^\s+1\s+(\d+)\s+", sta, flags=re.MULTILINE)
    odb_summary = json.loads(odb_json.read_text(encoding="utf-8"))
    def last(pattern: str) -> float:
        values = re.findall(pattern, message)
        if not values:
            raise ValueError(f"pattern not found in {job}.msg: {pattern}")
        return float(values[-1])
    return {
        "job": job,
        "input_path": str(input_path.relative_to(root)).replace("\\", "/"),
        "input_sha256": sha256(input_path),
        "abaqus_job_completed": ("Abaqus JOB " + job + " COMPLETED") in console,
        "sta_analysis_completed_successfully": "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta,
        "accepted_frames_including_initial": int(odb_summary["accepted_frames_including_initial"]),
        "completed_increments": int(max(int(value) for value in completed_rows)) if completed_rows else 0,
        "cutbacks": int(last(r"(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION")),
        "errors": int(last(r"(\d+)\s+ERROR MESSAGES")),
        "abaqus_cpu_s": last(r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)"),
        "abaqus_wallclock_s": last(r"WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)"),
        "all_requested_outputs_finite": bool(odb_summary["all_requested_outputs_finite"]),
        "max_abs_macro_reference_displacement_error": float(odb_summary["max_abs_macro_reference_displacement_error"]),
        "max_abs_periodic_equation_residual": float(odb_summary["max_abs_periodic_equation_residual"]),
        "odb_summary_path": str(odb_json.relative_to(root)).replace("\\", "/"),
        "odb_sha256": odb_summary["source_odb_sha256"],
        "local_evidence_sha256": {
            "console.log": sha256(directory / "console.log"),
            job + ".dat": sha256(directory / (job + ".dat")),
            job + ".msg": sha256(directory / (job + ".msg")),
            job + ".sta": sha256(directory / (job + ".sta")),
            job + ".odb": sha256(directory / (job + ".odb")),
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / "polycrystal_w45"
    coarse = [
        ("W45_PBC_TENSION", "solve_pbc_tension", "pbcten", "pbc_coarse30_tension_odb.json"),
        ("W45_PBC_COMPRESSION", "solve_pbc_compression", "pccmp", "pbc_coarse30_compression_odb.json"),
        ("W45_PBC_SHEAR", "solve_pbc_shear", "pcshr", "pbc_coarse30_shear_odb.json"),
        ("W45_PBC_NONPROP_CYCLE", "solve_pbc_nonprop", "pcnpr", "pbc_coarse30_nonprop_odb.json"),
    ]
    coarse_rows = []
    for path_id, temp_name, job, odb_name in coarse:
        inp = root / "experiments" / "polycrystal_w45" / "periodic" / f"{path_id}_RVE030_C12.inp"
        row = _run(root, temp_name, job, inp, out / odb_name)
        row["path_id"] = path_id
        coarse_rows.append(row)
    mesh_rows = []
    for level, temp_name, job, inp_name, odb_name in (
        ("coarse", "solve_pbc_tension", "pbcten", None, "pbc_coarse30_tension_odb.json"),
        ("medium", "solve_pbc_tension_m18", "pbcm18", "PC-W45-M05-RVE030-M18_PBC_TENSION.inp", "pbc_medium30_tension_odb.json"),
        ("fine", "solve_pbc_tension_f24", "pbcf24", "PC-W45-M05-RVE030-F24_PBC_TENSION.inp", "pbc_fine30_tension_odb.json"),
    ):
        inp = root / "experiments" / "polycrystal_w45" / ("periodic/W45_PBC_TENSION_RVE030_C12.inp" if inp_name is None else "mesh/" + inp_name)
        row = _run(root, temp_name, job, inp, out / odb_name)
        row["level"] = level
        mesh_rows.append(row)
    summary = {
        "schema_version": "polycrystal_w45_abaqus_run_summary_v1",
        "date_local": "2026-12-27",
        "solver": {
            "name": "Abaqus/Standard 2024",
            "user_library": "local precompiled offline Oxford library abaqus/compiled_oracle/standardU.dll",
            "cpus": 1,
            "note": "Raw ODB and logs stay in local ignored temp_w45_abaqus; hashes anchor extracted summaries.",
        },
        "coarse_periodic_paths": coarse_rows,
        "mesh_tension_runs": mesh_rows,
        "timing_scope": "Single-run reported Abaqus CPU/wall for implementation and planning only; not alternating repeated benchmark or speed claim.",
    }
    (out / "abaqus_w45_run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"coarse_paths": len(coarse_rows), "mesh_runs": len(mesh_rows)}))


if __name__ == "__main__":
    main()

