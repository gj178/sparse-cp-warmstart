"""W4/W5 periodic-fluctuation boundary conditions on the structured RVE.

Periodic displacement fluctuations are tied across opposite faces with a
spanning forest of Abaqus ``*Equation`` constraints.  Three unattached macro
reference nodes carry the nine components of the macroscopic displacement
jump H[:,j]*L_j.  A corner anchor removes rigid translation.  The spanning
forest includes every boundary node and exactly one fewer edge than nodes in
each periodic orbit, avoiding redundant equations at edges and corners.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Mapping, Sequence

from .w3_displacement import _amplitude_block
from .w3_displacement import resolve_amplitude


def _node_id(ix: int, iy: int, iz: int, resolution: int) -> int:
    side = resolution + 1
    return 1 + ix + side * (iy + side * iz)


def periodic_boundary_forest(resolution: int) -> dict[str, Any]:
    """Return a deterministic spanning forest of opposite-face node pairs."""

    n = int(resolution)
    if n < 2:
        raise ValueError("resolution must be at least two")
    adjacency: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], int, int]]] = defaultdict(list)
    boundary: set[tuple[int, int, int]] = set()
    for iz in range(n + 1):
        for iy in range(n + 1):
            for ix in range(n + 1):
                point = (ix, iy, iz)
                if not (ix in (0, n) or iy in (0, n) or iz in (0, n)):
                    continue
                boundary.add(point)
                coordinates = [ix, iy, iz]
                for axis in range(3):
                    if coordinates[axis] != 0:
                        continue
                    plus = coordinates.copy()
                    plus[axis] = n
                    minus_point = point
                    plus_point = (plus[0], plus[1], plus[2])
                    # u(plus) - u(minus) = +Delta_axis.
                    adjacency[minus_point].append((plus_point, +1, axis))
                    adjacency[plus_point].append((minus_point, -1, axis))
    for neighbors in adjacency.values():
        neighbors.sort(key=lambda item: (item[0], item[2], item[1]))

    visited: set[tuple[int, int, int]] = set()
    edges: list[dict[str, Any]] = []
    roots: list[tuple[int, int, int]] = []
    components = 0
    regular_nodes = (n + 1) ** 3
    macro_node_ids = {"X": regular_nodes + 1, "Y": regular_nodes + 2, "Z": regular_nodes + 3}
    axis_names = ("X", "Y", "Z")
    for root in sorted(boundary):
        if root in visited:
            continue
        components += 1
        roots.append(root)
        visited.add(root)
        queue: deque[tuple[int, int, int]] = deque([root])
        while queue:
            parent = queue.popleft()
            for child, sign, axis in adjacency[parent]:
                if child in visited:
                    continue
                visited.add(child)
                queue.append(child)
                # u(child) - u(parent) = sign * Delta_axis.
                edges.append(
                    {
                        "parent": parent,
                        "child": child,
                        "parent_id": _node_id(*parent, n),
                        "child_id": _node_id(*child, n),
                        "sign": sign,
                        "axis": axis,
                        "axis_name": axis_names[axis],
                        "macro_node_id": macro_node_ids[axis_names[axis]],
                    }
                )
    if visited != boundary:
        raise AssertionError("periodic boundary forest did not cover every boundary node")
    if len(edges) != len(boundary) - components:
        raise AssertionError("periodic boundary edges are not a spanning forest")
    return {
        "resolution": n,
        "regular_node_count": regular_nodes,
        "boundary_node_count": len(boundary),
        "orbit_count": components,
        "forest_edge_count": len(edges),
        "equation_count": 3 * len(edges),
        "macro_node_ids": macro_node_ids,
        "anchor_node_id": _node_id(0, 0, 0, n),
        "edges": edges,
    }


def macro_prescription_table(path: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand the nine reference DOFs, defaulting unspecified components to zero."""

    supplied = {(str(item["axis"]).upper(), int(item["dof"])): item for item in path["macro_prescriptions"]}
    free = {str(item).upper() for item in path.get("free_macro_dofs", [])}
    if len(supplied) != len(path["macro_prescriptions"]):
        raise ValueError(f"{path['id']} prescribes a macro reference DOF more than once")
    if free.intersection(f"{axis}{dof}" for axis, dof in supplied):
        raise ValueError(f"{path['id']} both prescribes and frees a macro reference DOF")
    table: list[dict[str, Any]] = []
    for axis in ("X", "Y", "Z"):
        for dof in (1, 2, 3):
            name = f"{axis}{dof}"
            item = supplied.get((axis, dof))
            if item is None:
                table.append({"axis": axis, "dof": dof, "value": 0.0, "amplitude": None, "free": name in free})
            else:
                table.append(
                    {
                        "axis": axis,
                        "dof": dof,
                        "value": float(item["value"]),
                        "amplitude": item.get("amplitude"),
                        "free": False,
                    }
                )
    return table


def macro_displacements(
    path: Mapping[str, Any],
    amplitudes: Mapping[str, Mapping[str, Any]],
    time: float,
) -> list[dict[str, Any]]:
    """Evaluate the nine reference-node displacement prescriptions at time."""

    rows = []
    for item in macro_prescription_table(path):
        if item["free"]:
            continue
        factor = 1.0 if item["amplitude"] is None else resolve_amplitude(amplitudes[str(item["amplitude"])]["definition"], time)
        rows.append({"axis": item["axis"], "dof": item["dof"], "value": float(item["value"]) * factor})
    return rows


def _insert_macro_nodes(prefix: str, forest: Mapping[str, Any]) -> str:
    marker = "*Element, type=C3D8"
    if prefix.count(marker) != 1:
        raise ValueError("base deck does not contain exactly one C3D8 element block")
    lines = ["** W4/W5 periodic macro reference nodes (not connected to elements)"]
    for axis_index, name in enumerate(("X", "Y", "Z")):
        node = int(forest["macro_node_ids"][name])
        lines.append(f"{node}, {-1.0 - axis_index:.1f}, {-1.0 - axis_index:.1f}, 0.")
    inserted = "\n".join(lines) + "\n" + marker
    return prefix.replace(marker, inserted, 1)


def _insert_assembly_sets(prefix: str, forest: Mapping[str, Any], instance_name: str) -> str:
    lines = ["** W4/W5 periodic anchor and macro reference node sets"]
    lines.extend(
        [
            f"*Nset, nset=W45_ANCHOR, internal, instance={instance_name}",
            str(forest["anchor_node_id"]),
        ]
    )
    for name in ("X", "Y", "Z"):
        lines.extend(
            [
                f"*Nset, nset=W45_MACRO_{name}, internal, instance={instance_name}",
                str(forest["macro_node_ids"][name]),
            ]
        )
    return prefix.replace("*End Assembly\n", "\n".join(lines) + "\n*End Assembly\n", 1)


def _equation_block(forest: Mapping[str, Any]) -> list[str]:
    lines = [
        "** W4/W5 spanning-forest periodic fluctuation equations",
        "** u(child)_i - u(parent)_i - sign*Delta_axis_i = 0",
    ]
    for edge in forest["edges"]:
        child = int(edge["child_id"])
        parent = int(edge["parent_id"])
        macro = int(edge["macro_node_id"])
        sign = int(edge["sign"])
        for dof in (1, 2, 3):
            lines.extend(
                [
                    "*Equation",
                    "3",
                    f"{child}, {dof}, 1.0, {parent}, {dof}, -1.0, {macro}, {dof}, {-float(sign):.1f}",
                ]
            )
    return lines


def _periodic_step_block(path: Mapping[str, Any], macro_table: Sequence[Mapping[str, Any]]) -> list[str]:
    common = path["common_step"]
    lines = [
        f"** W4/W5 periodic path {path['id']} ({path['family']})",
        f"** {path.get('description', '')}",
        f"*Step, name={path['step_name']}, nlgeom=YES, inc={int(common['max_increments'])}",
        "*Static",
        f"{float(common['initial_increment'])}, {float(path['time_period'])}, {float(common['minimum_increment'])}, {float(common['maximum_increment'])}",
        "*Boundary",
        "W45_ANCHOR, 1, 3, 0.0",
    ]
    for row in macro_table:
        if row["free"]:
            continue
        amplitude_name = row["amplitude"]
        if amplitude_name is None:
            lines.append("*Boundary")
        else:
            lines.append(f"*Boundary, amplitude={amplitude_name}")
        lines.append(f"W45_MACRO_{row['axis']}, {int(row['dof'])}, {int(row['dof'])}, {float(row['value']):.15g}")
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


def render_periodic_deck(
    base_text: str,
    path: Mapping[str, Any],
    resolved_amplitudes: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    marker = "** Neutral step for input processing only."
    if base_text.count(marker) != 1:
        raise ValueError("base deck does not contain one neutral W2 marker")
    prefix, _old_tail = base_text.split(marker, 1)
    prefix = re.sub(
        r"^\*\* W1 geometry deck:.*$",
        "** W4/W5 periodic-fluctuation mechanical input derived from frozen W2 geometry.",
        prefix,
        count=1,
        flags=re.MULTILINE,
    )
    prefix = prefix.replace(
        "** W1 geometry deck: the final step is a neutral input-processing check only; no load or boundary condition is prescribed.\n",
        "",
    )
    forest = periodic_boundary_forest(int(path["resolution"]))
    prefix = _insert_macro_nodes(prefix, forest)
    if prefix.count("*End Part") != 1:
        raise ValueError("base deck does not contain exactly one part terminator")
    prefix = prefix.replace("*End Part\n", "\n".join(_equation_block(forest)) + "\n*End Part\n", 1)
    instance_match = re.search(r"^\*Instance,\s*name=([^,\s]+)", prefix, flags=re.MULTILINE | re.IGNORECASE)
    instance_name = instance_match.group(1) if instance_match else "RVE30-1"
    prefix = _insert_assembly_sets(prefix, forest, instance_name)
    macro_table = macro_prescription_table(path)
    used = sorted(
        {
            str(row["amplitude"])
            for row in macro_table
            if row["amplitude"] is not None
        }
    )
    for name in used:
        if name not in resolved_amplitudes:
            raise ValueError(f"unknown amplitude {name}")
    lines = [
        prefix.rstrip(),
        *_amplitude_block({name: resolved_amplitudes[name] for name in used}),
        *_periodic_step_block(path, macro_table),
    ]
    checks = {
        "path_id": path["id"],
        "family": path["family"],
        "resolution": int(path["resolution"]),
        "regular_node_count": forest["regular_node_count"],
        "boundary_node_count": forest["boundary_node_count"],
        "orbit_count": forest["orbit_count"],
        "forest_edge_count": forest["forest_edge_count"],
        "equation_count": forest["equation_count"],
        "macro_node_ids": forest["macro_node_ids"],
        "anchor_node_id": forest["anchor_node_id"],
        "macro_prescription_count": sum(1 for row in macro_table if row["value"] != 0.0 or row["amplitude"] is not None),
        "used_amplitudes": used,
        "base_text_sha256": hashlib.sha256(base_text.encode("ascii")).hexdigest(),
    }
    return "\n".join(lines) + "\n", checks


def parse_periodic_deck(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    equations = 0
    refs: set[int] = set()
    macro_boundaries: list[tuple[str | None, str, int, float]] = []
    section = ""
    current_amp = None
    regular_nodes: list[int] = []
    in_nodes = False
    for raw in lines:
        line = raw.strip()
        low = line.lower()
        if low.startswith("*equation"):
            equations += 1
            section = "equation_terms"
        elif low.startswith("*boundary"):
            match = re.search(r"amplitude=([^,\s]+)", line, flags=re.IGNORECASE)
            current_amp = match.group(1).upper() if match else None
            section = "boundary"
        elif low == "*node" or low.startswith("*node,"):
            in_nodes = True
            section = "node"
        elif low.startswith("*element"):
            in_nodes = False
            section = ""
        elif low.startswith("*") and not low.startswith("**"):
            section = ""
        elif line and not line.startswith("**"):
            if section == "node":
                fields = [x.strip() for x in line.split(",")]
                if len(fields) >= 4:
                    regular_nodes.append(int(fields[0]))
            elif section == "equation_terms":
                if line != "1" and line != "3":
                    values = [x.strip() for x in line.split(",")]
                    if len(values) == 9 and line != "3":
                        for index in (0, 3, 6):
                            refs.add(int(values[index]))
            elif section == "boundary":
                fields = [x.strip() for x in line.split(",")]
                if len(fields) == 4 and fields[0].upper().startswith("W45_MACRO_"):
                    macro_boundaries.append((current_amp, fields[0].upper(), int(fields[1]), float(fields[3])))
    return {"equations": equations, "equation_or_boundary_node_ids": refs, "macro_boundaries": macro_boundaries, "regular_nodes_with_macro": len(regular_nodes)}

