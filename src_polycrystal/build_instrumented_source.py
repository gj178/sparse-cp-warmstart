"""Prepare a local instrumented derivative of the licensed UMAT for S05.

Only project-owned logger code is versioned.  Licensed source is copied to an
ignored temporary directory and patched there; the original source directory
is never edited.  The derivative adds hooks around an existing local Newton
iteration counter and does not alter constitutive equations.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"instrumentation anchor {label} occurred {count} times")
    return text.replace(old, new, 1)


def prepare(root: Path) -> dict[str, object]:
    root = root.resolve()
    source = root / "experiments" / "corrected_online_v2"
    target = (root / "temp_w5_instrumented" / "src").resolve()
    if root not in target.parents or target.name != "src":
        raise ValueError("instrumented derivative target escaped the workspace temp namespace")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for path in source.glob("*.f"):
        shutil.copy2(path, target / path.name)
    logger = root / "experiments" / "polycrystal_w5" / "instrumentation" / "w5_iter_logger.inc"
    shutil.copy2(logger, target / logger.name)

    umat_path = target / "OXFORD-UMAT.f"
    umat = umat_path.read_text(encoding="utf-8", errors="strict")
    umat = _replace_once(
        umat,
        '      include "userinputs.f"\n',
        '      include "w5_iter_logger.inc"\n      include "userinputs.f"\n',
        "logger include",
    )
    umat = _replace_once(
        umat,
        "      use online_predict, only: set_call_context\n",
        "      use online_predict, only: set_call_context\n      use w5_iter_logger, only: w5_iter_begin, w5_iter_end\n",
        "UMAT logger use",
    )
    umat = _replace_once(
        umat,
        "              call set_call_context(KINC,DSTRAN(1:6))\n",
        "              call set_call_context(KINC,DSTRAN(1:6))\n              call w5_iter_begin(NOEL,NPT,KINC,JSTEP(1))\n",
        "begin hook",
    )
    umat = _replace_once(
        umat,
        "     + sigma,jacobi)\n",
        "     + sigma,jacobi)\n              call w5_iter_end(PNEWDT)\n",
        "end hook",
    )
    umat_path.write_text(umat, encoding="utf-8", newline="\n")

    solver_path = target / "cpsolver.f"
    solver = solver_path.read_text(encoding="utf-8")
    solver = _replace_once(
        solver,
        "      use online_predict, only: online_add_iter\n",
        "      use online_predict, only: online_add_iter\n      use w5_iter_logger, only: w5_iter_add\n",
        "CP_Dunne logger use",
    )
    old_iter = "          call online_add_iter(iter)\n"
    if solver.count(old_iter) != 2:
        raise ValueError("expected two Dunne iteration hooks")
    solver = solver.replace(old_iter, old_iter + "          call w5_iter_add(iter)\n")
    old_inverse = "              call online_add_iter(iterinverse)\n"
    solver = _replace_once(
        solver,
        old_inverse,
        old_inverse + "              call w5_iter_add(iterinverse)\n",
        "inverse hook",
    )
    solver_path.write_text(solver, encoding="utf-8", newline="\n")

    metadata = {
        "schema_version": "polycrystal_s05_instrumented_source_build_v1",
        "status": "prepared_local_ignored_derivative",
        "original_source_dir": "experiments/corrected_online_v2",
        "derived_source_dir": "temp_w5_instrumented/src",
        "project_logger_source": "experiments/polycrystal_w5/instrumentation/w5_iter_logger.inc",
        "project_logger_sha256": sha256(logger),
        "patched_derivative_sha256": {"OXFORD-UMAT.f": sha256(umat_path), "cpsolver.f": sha256(solver_path)},
        "hooks": {
            "begin": "after set_call_context before solve",
            "add": "at each existing online_add_iter contribution: two Dunne_innerloop sites and one Hardie_inverse site",
            "end": "after solve before returning stress/tangent",
        },
        "logging_activation": "environment variable CP_W5_ITER_LOG selects CSV path; unset disables writes",
        "physical_change": "No constitutive, residual, tangent, update, cutback, or state equation is changed. Only integer iteration-count calls and logging are added.",
    }
    out = root / "results" / "polycrystal_w5" / "instrumented_source_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(prepare(root)))

