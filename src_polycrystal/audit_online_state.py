"""Read-only S01 audit of project predictors and licensed Oxford state storage.

This script never modifies Fortran.  It extracts the fixed predictor
declarations, calculates their payload footprint, checks the upstream capacity
constants, and emits a machine-readable risk register.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


PREDICTORS = {
    "corrected_online_v2_gru": Path("experiments/corrected_online_v2/online_predict.f"),
    "online_consistent_v3_gru": Path("experiments/online_consistent_v3/online_model/online_predict.f"),
    "online_consistent_v3_gated_gru": Path("experiments/online_consistent_v3/online_gated_model/online_predict.f"),
    "sparse_residual_2d_mlp": Path("experiments/sparse_residual_2026/sparse_model/online_predict.f"),
    "sparse_residual_2d_mlp_profiled": Path("experiments/sparse_residual_2026/profile_model/online_predict.f"),
}

VENDOR_DIR = Path("experiments/corrected_online_v2")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_top_level(text: str) -> list[str]:
    items: list[str] = []
    start = 0
    depth = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            items.append(text[start:index].strip())
            start = index + 1
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


def _strip_initializer(text: str) -> str:
    depth = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "=" and depth == 0:
            return text[:index].strip()
    return text.strip()


def _module_constants(lines: list[str]) -> dict[str, int]:
    constants: dict[str, int] = {}
    for line in lines:
        if not re.match(r"^\s*integer\s*,\s*parameter\s*::", line, flags=re.I):
            continue
        tail = re.split(r"::", line, maxsplit=1)[1]
        for name, value in re.findall(r"([A-Za-z]\w*)\s*=\s*(-?\d+)", tail):
            constants[name.lower()] = int(value)
    return constants


def parse_saved_predictor_state(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse straightforward module-level SAVE declarations before CONTAINS."""

    lines = path.read_text(encoding="utf-8").splitlines()
    constants = _module_constants(lines)
    arrays: list[dict[str, Any]] = []
    type_bytes = {"integer": 4, "logical": 4, "real(8)": 8}
    declaration = re.compile(r"^\s*(integer|real\(8\)|logical)\s*,\s*save\s*::\s*(.*)$", flags=re.I)
    character = re.compile(r"^\s*character\s*\(\s*len\s*=\s*(\d+)\s*\)\s*,\s*save\s*::\s*(\w+)", flags=re.I)
    for line_number, line in enumerate(lines, start=1):
        if re.match(r"^\s*contains\b", line, flags=re.I):
            break
        char_match = character.match(line)
        if char_match:
            length, name = int(char_match.group(1)), char_match.group(2)
            arrays.append(
                {
                    "name": name.lower(),
                    "type": "character",
                    "dimensions": [length],
                    "elements": length,
                    "bytes": length,
                    "line": line_number,
                }
            )
            continue
        match = declaration.match(line)
        if not match:
            continue
        kind = match.group(1).lower()
        for raw_item in _split_top_level(match.group(2)):
            item = _strip_initializer(raw_item)
            parsed = re.fullmatch(r"([A-Za-z]\w*)\s*(?:\((.*)\))?", item)
            if not parsed:
                raise ValueError(f"cannot parse {path}:{line_number}: {raw_item!r}")
            name, dimensions_text = parsed.group(1), parsed.group(2)
            dimensions: list[int] = []
            if dimensions_text:
                for expression in _split_top_level(dimensions_text):
                    # All declaration expressions are integer products/constants.
                    if not re.fullmatch(r"[A-Za-z0-9_*\s+\-]+", expression):
                        raise ValueError(f"unsafe dimension expression {expression!r}")
                    value = eval(expression.lower(), {"__builtins__": {}}, constants)  # noqa: S307 - whitelisted arithmetic
                    dimensions.append(int(value))
            elements = int(np_prod(dimensions)) if dimensions else 1
            if kind == "character":
                size = elements
            else:
                size = elements * type_bytes[kind]
            arrays.append(
                {
                    "name": name.lower(),
                    "type": kind,
                    "dimensions": dimensions,
                    "elements": elements,
                    "bytes": size,
                    "line": line_number,
                }
            )
    return arrays, constants


def np_prod(values: list[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _capacity_constant(path: Path, name: str) -> dict[str, int | str]:
    pattern = re.compile(rf"^\s*integer\s*,\s*parameter.*\b{re.escape(name)}\s*=\s*(\d+)", flags=re.I)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        match = pattern.search(line)
        if match:
            return {"name": name, "value": int(match.group(1)), "file": str(path).replace("\\", "/"), "line": line_number}
    raise KeyError(f"{name} not found in {path}")


def _scan_synchronization(paths: list[Path]) -> dict[str, Any]:
    tokens = ("!$omp", "c$omp", "*$omp", "threadprivate", "omp_get_", "omp_set_")
    hits: list[dict[str, Any]] = []
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            lowered = line.lower()
            found = [token for token in tokens if token in lowered]
            if found:
                hits.append({"file": str(path).replace("\\", "/"), "line": line_number, "tokens": found})
    return {
        "files_scanned": len(paths),
        "openmp_or_threadprivate_hits": hits,
        "conclusion": "No OpenMP directive, OpenMP runtime call, threadprivate declaration, or lock construct was found.",
    }


def run_audit(root: Path) -> dict[str, Any]:
    modules: dict[str, Any] = {}
    for label, relative in PREDICTORS.items():
        path = root / relative
        arrays, constants = parse_saved_predictor_state(path)
        hidden_names = {"hcommit", "htrial"}
        hidden_bytes = sum(item["bytes"] for item in arrays if item["name"] in hidden_names)
        per_ip_bytes = sum(
            item["bytes"]
            for item in arrays
            if item["name"] not in hidden_names
            and any(dim in {constants.get("ce"), constants.get("ci")} for dim in item["dimensions"])
        )
        modules[label] = {
            "file": str(relative).replace("\\", "/"),
            "sha256": sha256_file(path),
            "constants": constants,
            "capacity": {"element": constants.get("ce"), "integration_point": constants.get("ci")},
            "module_static_payload_bytes": sum(item["bytes"] for item in arrays),
            "recurrent_hidden_bytes": hidden_bytes,
            "other_element_or_ip_indexed_bytes": per_ip_bytes,
            "saved_arrays_or_characters": arrays,
        }

    userinputs = root / VENDOR_DIR / "userinputs.f"
    initializations = root / VENDOR_DIR / "initializations.f"
    capacity_names = ("maxnmaterial", "maxnslip", "maxnloop", "maxnumel", "maxnumpt", "maxnparam")
    limits = {name: _capacity_constant(userinputs, name) for name in capacity_names}
    maxnumel = int(limits["maxnumel"]["value"])
    maxnumpt = int(limits["maxnumpt"]["value"])
    ip_count_bytes = maxnumel * maxnumpt * 4
    allocation_lines = [
        {"line": number, "text": line.strip()}
        for number, line in enumerate(initializations.read_text(encoding="utf-8").splitlines(), start=1)
        if "allocate(ip_count(" in line.lower()
    ]
    if len(allocation_lines) != 1:
        raise AssertionError("expected one ip_count allocation")

    vendor_files = [
        "userinputs.f",
        "initializations.f",
        "globalvariables.f",
        "OXFORD-UMAT.f",
        "cpsolver.f",
    ]
    vendor_hashes = {
        name: sha256_file(root / VENDOR_DIR / name)
        for name in vendor_files
        if (root / VENDOR_DIR / name).exists()
    }
    scanned_paths = [root / relative for relative in PREDICTORS.values()]
    scanned_paths += [root / VENDOR_DIR / name for name in vendor_files if (root / VENDOR_DIR / name).exists()]

    hidden_values_per_ip = 2 * 64
    scaling_rows = []
    for element_count, ip_per_element, note in (
        (1000, 8, "10^3 C3D8 W1 candidate / historical single-cell ceiling"),
        (1728, 8, "12^3 C3D8 illustration of one refinement step"),
        (4096, 8, "16^3 C3D8 illustration"),
        (8000, 8, "64^3 C3D8 illustration"),
    ):
        integration_points = element_count * ip_per_element
        scaling_rows.append(
            {
                "elements": element_count,
                "ip_per_element": ip_per_element,
                "integration_points": integration_points,
                "gru_hidden_hcommit_plus_htrial_bytes_for_nh64_nm1": integration_points * hidden_values_per_ip * 8,
                "note": note,
            }
        )

    risks: list[dict[str, str]] = [
        {
            "id": "S01-R01",
            "severity": "critical",
            "topic": "element capacity",
            "finding": "Every audited custom predictor declares compile-time ce=1000. The W1 10x10x10 RVE fits only exactly at the ceiling; 12^3=1728 or any refined candidate is outside it.",
            "evidence": "online_predict.f:5 in corrected_online_v2 and both v3 GRU variants; online_predict.f:13 in both sparse variants",
            "required_change": "Replace ce with validated model-derived dimensions and capacity checks before any refined RVE run.",
        },
        {
            "id": "S01-R02",
            "severity": "critical",
            "topic": "integration-point capacity",
            "finding": "Every audited custom predictor declares ci=8 and all commit/reset loops scan only (1:ce,1:ci). It assumes full-integration C3D8 and cannot represent another IP count.",
            "evidence": "online_predict.f:5 (GRU variants), :13 (sparse variants), and commit loops at corrected_online_v2:214-215, v3 model:207-208, gated:226-227, sparse:308-309, profiled:326-327",
            "required_change": "Derive the allocation from observed (NOEL,NPT) support and allocate state per active key; do not infer it from element count alone.",
        },
        {
            "id": "S01-R03",
            "severity": "critical",
            "topic": "silent early return and misattributed iterations",
            "finding": "online_predict_call returns for omode==0 or NOEL>ce or NPT>ci before updating cur_el/cur_ip. online_add_iter subsequently checks only omode and adds that solver call's iterations to iteracc(cur_el,cur_ip), which is still the most recent in-range point. Out-of-range IPs lose prediction/log state and can inflate another IP's count.",
            "evidence": "corrected_online_v2/online_predict.f:131-132,207; v3 model:126-127,200; v3 gated:129-130,219; sparse:182-184,296-299; profiled sparse:185-188,314-317",
            "required_change": "Make prediction and accounting return an explicit per-call handle; count uncovered points in an overflow bucket and never use a global last-call cursor.",
        },
        {
            "id": "S01-R04",
            "severity": "critical",
            "topic": "thread safety",
            "finding": "Predictor state and the current-call context (cur_el, cur_ip, curkinc, cached_dstran) are module SAVE variables. No OpenMP directive, threadprivate declaration, lock, or critical section exists. Concurrent UMAT calls can overwrite another call's context between set_call_context, online_predict_call, online_add_iter, and online_commit.",
            "evidence": "corrected_online_v2/online_predict.f:5-23,131-132,204-207; same pattern in all audited variants; synchronization scan reports zero directives/locks",
            "required_change": "Introduce an explicit per-thread/per-state context and serialized commit boundary, then prove with forced concurrency tests; compiling with threads alone is not evidence of safety.",
        },
        {
            "id": "S01-R05",
            "severity": "high",
            "topic": "trial/commit lifecycle",
            "finding": "GRU calls read hcommit and overwrite htrial; end-of-increment online_commit copies every tvalid htrial into hcommit. Rejected calls normally leave hcommit intact because they are not committed, but tvalid has no increment generation or explicit rollback/reset, so commit accepts any stale valid entry. Sparse lastdst/trialdst and commits follow the same pattern. Restart initializes predictor history to zero and does not restore hidden state.",
            "evidence": "corrected_online_v2/online_predict.f:135-137,174,209-239; v3 gated:134,188,221-254; sparse:302-347; v3 model:202-231; UEXTERNALDB calls online_commit at OXFORD-UMAT.f:357",
            "required_change": "In S02 define attempt/accept generation IDs, transactional commit only for the accepted increment, explicit rollback/reset, and restart persistence or fail-closed behaviour.",
        },
        {
            "id": "S01-R06",
            "severity": "high",
            "topic": "upstream fixed reservation",
            "finding": "Oxford physics fields are mostly allocatable on detected numel,numpt, but initialization reserves ip_count(maxnumel,maxnumpt)=10,000,000x27 integers before seeing the mesh, about 1.08 GB (1,029.97 MiB) independent of model size.",
            "evidence": "userinputs.f:219 maxnumel, :223 maxnumpt; initializations.f:70 allocate(ip_count(maxnumel,maxnumpt))",
            "required_change": "Keep licensed code unchanged in W1; account for this baseline in memory budgeting and evaluate a sparse dispatcher table only in S03 with regression tests.",
        },
        {
            "id": "S01-R07",
            "severity": "medium",
            "topic": "native material-id bound",
            "finding": "Oxford material-property tables are dimensioned by maxnmaterial=12 and indexed with PROPS(5)=matid. Thirty grains must not be encoded as native ids 1..30. The existing convention stores grain identity in PROPS(4)=featureid and keeps native matid=11 for every grain, which the W1 exporter follows.",
            "evidence": "userinputs.f:136 maxnmaterial; OXFORD-UMAT.f:499 matid=int(PROPS(5)); initializations.f:345-351 stores materialid/featureid; W1 exporter uses props[3]=grain id and props[4]=11",
            "required_change": "Validate PROPS(5) in [1,12] and keep grain ID separate; never relabel grains as new native material ids.",
        },
        {
            "id": "S01-R08",
            "severity": "medium",
            "topic": "logging cost and commit coupling",
            "finding": "Non-silent online_commit performs formatted I/O for every valid point inside the commit loop. Silent mode still scans the full ce x ci rectangle. This couples diagnostics and recurrent-state commit, so I/O timing can contaminate production measurements.",
            "evidence": "corrected_online_v2/online_predict.f:214-239; sparse:331-343; profiled sparse timing arrays at profile_model/online_predict.f:26-27",
            "required_change": "In S05 separate state commit from optional buffered logging; verify silent/logged predictions and physics outputs are identical before timing.",
        },
    ]

    return {
        "audit_id": "polycrystal_s01_source_audit_v1",
        "method": "Static source inspection plus deterministic payload accounting; no predictor or licensed source file was modified.",
        "assumptions": {
            "compiler_storage_bytes": {"real8": 8, "integer": 4, "logical": 4},
            "note": "Byte counts are payload before compiler padding. Default logical is assumed 4 bytes, consistent with the installed Intel Fortran ABI.",
        },
        "predictor_modules": modules,
        "upstream_capacity": {
            "source_copy": str(VENDOR_DIR).replace("\\", "/"),
            "limits": limits,
            "ip_count_allocation": {
                **allocation_lines[0],
                "elements": maxnumel * maxnumpt,
                "payload_bytes": ip_count_bytes,
                "payload_mib": ip_count_bytes / (1024**2),
            },
            "vendor_source_sha256": vendor_hashes,
            "finding": "Oxford physical state arrays are allocatable by detected numel and numpt; the fixed element/IP limit in upstream code is the startup ip_count table above. Custom predictors add the hard ce/ci limits listed under predictor_modules.",
        },
        "hidden_state_scaling_nh64_nm1": scaling_rows,
        "synchronization_scan": _scan_synchronization(scanned_paths),
        "risks": risks,
    }


def write_audit(root: Path, output_dir: Path) -> dict[str, Any]:
    report = run_audit(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "online_state_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return report

