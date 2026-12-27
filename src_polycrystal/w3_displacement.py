"""W3/M04 displacement-controlled boundary and loading-path generator.

The W3 paths use homogeneous displacement conditions on selected faces of
the structured RVE.  They are intended to establish mechanically meaningful,
auditable loading protocols while periodic MPCS are developed.  Every deck
is rendered deterministically from the frozen W2 coarse RVE geometry and a
JSON path specification.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SET_NAMES = ("W3_XMIN", "W3_XMAX", "W3_YMIN", "W3_YMAX", "W3_ZMIN", "W3_ZMAX")


def node_id(ix: int, iy: int, iz: int, resolution: int) -> int:
    side = resolution + 1
    return 1 + ix + side * (iy + side * iz)


def boundary_node_sets(resolution: int) -> dict[str, list[int]]:
    """Return ordered node ids for the six faces of the structured cube."""

    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    sets: dict[str, set[int]] = {name: set() for name in SET_NAMES}
    n = resolution
    for iz in range(n + 1):
        for iy in range(n + 1):
            for ix in range(n + 1):
                identifier = node_id(ix, iy, iz, n)
                if ix == 0:
                    sets["W3_XMIN"].add(identifier)
                if ix == n:
                    sets["W3_XMAX"].add(identifier)
                if iy == 0:
                    sets["W3_YMIN"].add(identifier)
                if iy == n:
                    sets["W3_YMAX"].add(identifier)
                if iz == 0:
                    sets["W3_ZMIN"].add(identifier)
                if iz == n:
                    sets["W3_ZMAX"].add(identifier)
    return {name: sorted(values) for name, values in sets.items()}


def node_coordinates(resolution: int) -> dict[int, tuple[float, float, float]]:
    """Coordinates matching ``abaqus_export.build_voxel_mesh`` node numbering."""

    coordinates: dict[int, tuple[float, float, float]] = {}
    for iz in range(resolution + 1):
        for iy in range(resolution + 1):
            for ix in range(resolution + 1):
                coordinates[node_id(ix, iy, iz, resolution)] = (
                    ix / resolution,
                    iy / resolution,
                    iz / resolution,
                )
    return coordinates


def resolve_amplitude(definition: Mapping[str, Any], time: float) -> float:
    """Evaluate one normalized amplitude definition at a step time."""

    kind = str(definition["kind"])
    period = float(definition.get("time_period", 1.0))
    if kind == "tabular":
        points = np.asarray(definition["points"], dtype=np.float64)
        return float(np.interp(time, points[:, 0], points[:, 1]))
    phase = 2.0 * math.pi * time / period
    if kind == "one_minus_cos":
        return 1.0 - math.cos(phase)
    if kind == "sine":
        return math.sin(phase)
    raise ValueError(f"unsupported amplitude kind: {kind}")


def resolve_amplitudes(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Expand analytic amplitude shapes to explicit tabular records."""

    sample_count = int(config["common_step"]["amplitude_samples"])
    if sample_count < 3:
        raise ValueError("at least three amplitude samples are required")
    times = np.linspace(0.0, 1.0, sample_count)
    resolved: dict[str, dict[str, Any]] = {}
    for definition in config["amplitudes"]:
        name = str(definition["name"])
        if name in resolved:
            raise ValueError(f"duplicate amplitude {name}")
        if definition["kind"] == "tabular":
            points = [[float(x), float(y)] for x, y in definition["points"]]
            if points[0][0] != 0.0 or points[-1][0] != 1.0:
                raise ValueError(f"{name} must span [0,1]")
        else:
            points = []
            for time in times:
                value = float(resolve_amplitude(definition, float(time)))
                if abs(value) < 1.0e-14:
                    value = 0.0
                points.append([float(time), value])
        resolved[name] = {
            "name": name,
            "definition": dict(definition),
            "points": points,
        }
    return resolved


def effective_displacements(
    path: Mapping[str, Any],
    amplitudes: Mapping[str, Mapping[str, Any]],
    time: float,
) -> list[dict[str, Any]]:
    """Return prescribed displacement for each face-set/dof prescription."""

    rows: list[dict[str, Any]] = []
    for item in path["prescriptions"]:
        amplitude_name = item.get("amplitude")
        factor = 1.0 if amplitude_name is None else resolve_amplitude(amplitudes[str(amplitude_name)]["definition"], time)
        rows.append(
            {
                "set": str(item["set"]),
                "dof": int(item["dof"]),
                "value": float(item["value"]) * factor,
                "base_magnitude": float(item["value"]),
                "amplitude": amplitude_name,
            }
        )
    return rows


def check_path_kinematics(
    path: Mapping[str, Any],
    amplitudes: Mapping[str, Mapping[str, Any]],
    sets: Mapping[str, Sequence[int]],
    coordinates: Mapping[int, tuple[float, float, float]],
) -> dict[str, Any]:
    """Audit uniqueness, initial compatibility, rigidity, and target values."""

    prescriptions = path["prescriptions"]
    keys = [(str(item["set"]), int(item["dof"])) for item in prescriptions]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{path['id']} prescribes the same face/dof more than once")
    for item in prescriptions:
        if item["set"] not in sets:
            raise ValueError(f"unknown node set {item['set']}")
        if int(item["dof"]) not in (1, 2, 3):
            raise ValueError("dof must be 1, 2, or 3")
        if item.get("amplitude") is not None and item["amplitude"] not in amplitudes:
            raise ValueError(f"unknown amplitude {item['amplitude']}")

    at_zero = effective_displacements(path, amplitudes, 0.0)
    if any(abs(float(row["value"])) > 1.0e-15 for row in at_zero):
        raise AssertionError(f"{path['id']} has a nonzero displacement jump at step start")
    at_end = effective_displacements(path, amplitudes, 1.0)

    # Project the six rigid-body modes onto all homogeneous constrained DOFs.
    rigid_rows: list[list[float]] = []
    constrained_dofs = 0
    for item in prescriptions:
        for identifier in sets[str(item["set"])]:
            x, y, z = coordinates[int(identifier)]
            dof = int(item["dof"])
            translations = [1.0 if dof == axis else 0.0 for axis in (1, 2, 3)]
            # u = omega x r for rotations about x,y,z.
            rotations = [
                0.0 if dof == 1 else (-z if dof == 2 else y),  # omega_x
                z if dof == 1 else (0.0 if dof == 2 else -x),  # omega_y
                -y if dof == 1 else (x if dof == 2 else 0.0),  # omega_z
            ]
            rigid_rows.append(translations + rotations)
            constrained_dofs += 1
    rigidity_matrix = np.asarray(rigid_rows, dtype=np.float64)
    rank = int(np.linalg.matrix_rank(rigidity_matrix))
    if rank != 6:
        raise AssertionError(f"{path['id']} leaves {6-rank} rigid mode(s) unconstrained (rank {rank})")

    expected_end = {str(k): float(v) for k, v in path.get("expected_endpoint_displacements", {}).items()}
    actual_end = {f"{row['set']}:{row['dof']}": float(row["value"]) for row in at_end}
    for key, expected in expected_end.items():
        if abs(actual_end[key] - expected) > 1.0e-14:
            raise AssertionError(f"{path['id']} endpoint {key}: expected {expected}, got {actual_end[key]}")

    return {
        "path_id": path["id"],
        "family": path["family"],
        "unique_prescriptions": len(keys),
        "constrained_boundary_dofs_including_shared_nodes": constrained_dofs,
        "rigid_body_rank": rank,
        "initial_displacements_all_zero": True,
        "endpoint_displacements": actual_end,
        "endpoint_matches_spec": True,
    }


def _wrap_integers(values: Sequence[int], per_line: int = 16) -> list[str]:
    tokens = [str(int(value)) for value in values]
    return [", ".join(tokens[index : index + per_line]) for index in range(0, len(tokens), per_line)]


def _nset_block(sets: Mapping[str, Sequence[int]], instance_name: str = "RVE30-1") -> list[str]:
    lines = ["** W3 displacement boundary node sets"]
    for name in SET_NAMES:
        lines.append(f"*Nset, nset={name}, internal, instance={instance_name}")
        lines.extend(_wrap_integers(sets[name]))
    return lines


def _amplitude_block(amplitudes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for name in sorted(amplitudes):
        lines.append(f"** Normalized W3 amplitude {name}")
        lines.append(f"*Amplitude, name={name}, definition=TABULAR")
        for time, value in amplitudes[name]["points"]:
            lines.append(f"{float(time):.12g}, {float(value):.15g}")
    return lines


def _step_block(path: Mapping[str, Any], resolved_amplitudes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    common = path["common_step"]
    lines = [
        f"** W3 path {path['id']} ({path['family']}); displacement-controlled",
        f"** {path.get('description', '')}",
        f"*Step, name={path['step_name']}, nlgeom=YES, inc={int(common['max_increments'])}",
        "*Static",
        f"{float(common['initial_increment'])}, {float(path['time_period'])}, {float(common['minimum_increment'])}, {float(common['maximum_increment'])}",
    ]
    for item in path["prescriptions"]:
        amplitude_name = item.get("amplitude")
        if amplitude_name is None:
            lines.append("*Boundary")
        else:
            # Resolve the definition to ensure the referenced amplitude exists.
            if str(amplitude_name) not in resolved_amplitudes:
                raise ValueError(f"missing amplitude {amplitude_name}")
            lines.append(f"*Boundary, amplitude={amplitude_name}")
        lines.append(f"{item['set']}, {int(item['dof'])}, {int(item['dof'])}, {float(item['value']):.15g}")
    lines.extend(
        [
            "*Restart, write, frequency=0",
            "*Output, field, frequency=1",
            "*Node Output",
            "U, RF",
            "*Element Output, directions=YES",
            "S, LE, SDV",
            "*Output, history, frequency=1",
        ]
    )
    for history in path["history_sets"]:
        lines.append(f"*Node Output, nset={history['set']}")
        lines.append(str(history["components"]))
    lines.append("*End Step")
    return lines


def render_displacement_deck(
    base_text: str,
    path: Mapping[str, Any],
    resolved_amplitudes: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Replace the neutral W2 step with W3 amplitude-driven boundary conditions."""

    marker = "** Neutral step for input processing only."
    if base_text.count(marker) != 1:
        raise ValueError("base deck does not contain exactly one neutral W2 step marker")
    prefix, _old_tail = base_text.split(marker, 1)
    prefix = re.sub(
        r"^\*\* W1 geometry deck:.*$",
        "** W3 mechanical input derived from the frozen W2 geometry deck; displacement-controlled.",
        prefix,
        count=1,
        flags=re.MULTILINE,
    )
    if prefix.count("*End Assembly") != 1:
        raise ValueError("base deck does not contain exactly one assembly terminator")
    resolution = int(path["resolution"])
    sets = boundary_node_sets(resolution)
    coordinates = node_coordinates(resolution)
    checks = check_path_kinematics(path, resolved_amplitudes, sets, coordinates)
    instance_match = re.search(r"^\*Instance,\s*name=([^,\s]+)", prefix, flags=re.MULTILINE | re.IGNORECASE)
    instance_name = instance_match.group(1) if instance_match else "RVE30-1"
    sets_block = list(_nset_block(sets, instance_name))
    prefix = prefix.replace("*End Assembly\n", "\n".join(sets_block) + "\n*End Assembly\n", 1)
    # The old header says the final step is a neutral check; replace it with
    # an accurate W3 description while leaving all mesh/material records intact.
    prefix = prefix.replace(
        "** W1 geometry deck: the final step is a neutral input-processing check only; no load or boundary condition is prescribed.\n",
        "",
    )
    full_path_amplitudes = {
        name: resolved_amplitudes[name]
        for name in sorted({str(item["amplitude"]) for item in path["prescriptions"] if item.get("amplitude") is not None})
    }
    lines = [prefix.rstrip(), *_amplitude_block(full_path_amplitudes), *_step_block(path, resolved_amplitudes)]
    text = "\n".join(lines) + "\n"
    checks["base_text_sha256"] = hashlib.sha256(base_text.encode("ascii")).hexdigest()
    return text, checks


def parse_w3_deck(text: str) -> dict[str, Any]:
    """Independent lightweight readback for the rendered mechanical records."""

    lines = text.splitlines()
    sets: dict[str, list[int]] = {}
    amplitudes: dict[str, list[tuple[float, float]]] = {}
    boundaries: list[tuple[str | None, str, int, int, float]] = []
    section = ""
    current_set = ""
    current_amplitude = ""
    step_found = False
    for raw in lines:
        line = raw.strip()
        low = line.lower()
        if low.startswith("*nset"):
            match = re.search(r"nset=([^,\s]+)", line, flags=re.IGNORECASE)
            if not match:
                raise ValueError(f"Nset without name: {line}")
            current_set = match.group(1).upper()
            sets[current_set] = []
            section = "nset"
        elif low.startswith("*amplitude"):
            match = re.search(r"name=([^,\s]+)", line, flags=re.IGNORECASE)
            if not match:
                raise ValueError(f"Amplitude without name: {line}")
            current_amplitude = match.group(1).upper()
            amplitudes[current_amplitude] = []
            section = "amplitude"
        elif low.startswith("*boundary"):
            match = re.search(r"amplitude=([^,\s]+)", line, flags=re.IGNORECASE)
            amp = match.group(1).upper() if match else None
            section = "boundary"
            current_amplitude = amp or ""
        elif low.startswith("*step"):
            step_found = True
            section = "step"
        elif low.startswith("*end step"):
            section = ""
        elif low.startswith("*"):
            section = ""
        elif line and not line.startswith("**"):
            if section == "nset":
                sets[current_set].extend(int(item.strip()) for item in line.split(",") if item.strip())
            elif section == "amplitude":
                fields = [item.strip() for item in line.split(",") if item.strip()]
                if len(fields) >= 2:
                    amplitudes[current_amplitude].append((float(fields[0]), float(fields[1])))
            elif section == "boundary":
                fields = [item.strip() for item in line.split(",")]
                if len(fields) == 4:
                    boundaries.append((current_amplitude or None, fields[0].upper(), int(fields[1]), int(fields[2]), float(fields[3])))
    return {"sets": sets, "amplitudes": amplitudes, "boundaries": boundaries, "step_found": step_found}

