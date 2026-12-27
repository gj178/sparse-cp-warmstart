"""Prepare ignored W6 UMAT derivative with timing and accepted-event hooks."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"W6 instrumentation anchor {label} occurred {count} times")
    return text.replace(old, new, 1)


def prepare(root: Path) -> dict[str, object]:
    root = root.resolve()
    source = root / "experiments" / "corrected_online_v2"
    target = (root / "temp_w6_instrumented" / "src").resolve()
    if root not in target.parents or target.name != "src":
        raise ValueError("W6 derivative target escaped workspace temp namespace")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for path in source.glob("*.f"):
        shutil.copy2(path, target / path.name)
    logger = root / "experiments" / "polycrystal_w6" / "instrumentation" / "w6_iter_logger.inc"
    shutil.copy2(logger, target / logger.name)
    umat_path = target / "OXFORD-UMAT.f"
    umat = umat_path.read_text(encoding="utf-8")
    umat = once(umat, '      include "userinputs.f"\n', '      include "w6_iter_logger.inc"\n      include "userinputs.f"\n', "logger include")
    umat = once(umat, "      use online_predict, only: online_init, online_commit\n", "      use online_predict, only: online_init, online_commit\n      use w6_iter_logger, only: w6_iter_mark_accepted\n", "UEXTERNALDB logger use")
    umat = once(umat, "      if (LOP==2) then\n", "      if (LOP==2) then\n          call w6_iter_mark_accepted(KSTEP,KINC,TIME(2))\n", "accepted marker")
    umat = once(umat, "      use online_predict, only: set_call_context\n", "      use online_predict, only: set_call_context\n      use w6_iter_logger, only: w6_iter_begin, w6_iter_end\n", "UMAT logger use")
    umat = once(umat, "              call set_call_context(KINC,DSTRAN(1:6))\n", "              call set_call_context(KINC,DSTRAN(1:6))\n              call w6_iter_begin(NOEL,NPT,KINC,JSTEP(1))\n", "begin")
    umat = once(umat, "     + sigma,jacobi)\n", "     + sigma,jacobi)\n              call w6_iter_end(PNEWDT)\n", "end")
    umat_path.write_text(umat, encoding="utf-8", newline="\n")
    solver_path = target / "cpsolver.f"
    solver = solver_path.read_text(encoding="utf-8")
    solver = once(solver, "      use online_predict, only: online_add_iter\n", "      use online_predict, only: online_add_iter\n      use w6_iter_logger, only: w6_iter_add\n", "CP logger use")
    old_iter = "          call online_add_iter(iter)\n"
    if solver.count(old_iter) != 2:
        raise ValueError("expected two Dunne iteration call sites")
    solver = solver.replace(old_iter, old_iter + "          call w6_iter_add(iter)\n")
    old_inverse = "              call online_add_iter(iterinverse)\n"
    solver = once(solver, old_inverse, old_inverse + "              call w6_iter_add(iterinverse)\n", "inverse")
    solver_path.write_text(solver, encoding="utf-8", newline="\n")
    metadata = {
        "schema_version": "polycrystal_w6_instrumented_source_build_v1",
        "status": "prepared_local_ignored_derivative",
        "original_source_dir": "experiments/corrected_online_v2",
        "derived_source_dir": "temp_w6_instrumented/src",
        "project_logger_source": "experiments/polycrystal_w6/instrumentation/w6_iter_logger.inc",
        "project_logger_sha256": sha256(logger),
        "patched_derivative_sha256": {"OXFORD-UMAT.f": sha256(umat_path), "cpsolver.f": sha256(solver_path)},
        "purpose": "W5 local iteration count plus W6 accepted-increment event marker and per-call system_clock duration. Gate flag APIs exist but offline constitutive run leaves them zero. No physical equations changed.",
    }
    out = root / "results" / "polycrystal_w6" / "instrumented_source_v2_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(prepare(root)))

