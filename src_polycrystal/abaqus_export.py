"""Convert the structured periodic-voxel RVE into a C3D8 Abaqus input deck."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class VoxelMesh:
    resolution: int
    nodes: np.ndarray
    connectivity: np.ndarray
    element_grain_zero_based: np.ndarray
    spacing: float


def build_voxel_mesh(labels: np.ndarray) -> VoxelMesh:
    """Create a conforming, conformal C3D8 voxel mesh on [0, 1]^3.

    Node ordering follows the Abaqus C3D8 convention: four bottom-face
    nodes counter-clockwise when viewed from +z, followed by their four
    corresponding top-face nodes.  Element IDs are ordered with x varying
    fastest, then y, then z.
    """

    grain_map = np.asarray(labels)
    if grain_map.ndim != 3 or len(set(grain_map.shape)) != 1:
        raise ValueError("labels must be a cubic 3-D array")
    n = int(grain_map.shape[0])
    if n < 2:
        raise ValueError("resolution must be at least 2")
    axis = np.arange(n + 1, dtype=np.float64) / n

    def node_id(ix: int, iy: int, iz: int) -> int:
        return 1 + ix + (n + 1) * (iy + (n + 1) * iz)

    # np.meshgrid with indexing='ij' gives nodes[ix, iy, iz], matching node_id.
    xg, yg, zg = np.meshgrid(axis, axis, axis, indexing="ij")
    nodes = np.column_stack((xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F")))
    nodes = nodes.astype(np.float64, copy=False)

    element_count = n**3
    connectivity = np.empty((element_count, 8), dtype=np.int64)
    for element in range(element_count):
        ix = element % n
        iy = (element // n) % n
        iz = element // (n * n)
        connectivity[element] = (
            node_id(ix, iy, iz),
            node_id(ix + 1, iy, iz),
            node_id(ix + 1, iy + 1, iz),
            node_id(ix, iy + 1, iz),
            node_id(ix, iy, iz + 1),
            node_id(ix + 1, iy, iz + 1),
            node_id(ix + 1, iy + 1, iz + 1),
            node_id(ix, iy + 1, iz + 1),
        )
    element_grain = grain_map.ravel(order="F").astype(np.int32, copy=False)
    mesh = VoxelMesh(
        resolution=n,
        nodes=nodes,
        connectivity=connectivity,
        element_grain_zero_based=element_grain,
        spacing=1.0 / n,
    )
    validate_voxel_mesh(mesh, int(np.max(grain_map)) + 1)
    return mesh


def validate_voxel_mesh(mesh: VoxelMesh, grain_count: int) -> dict[str, float | int | bool]:
    """Check indexing, covering, node valence, and C3D8 orientation."""

    n = mesh.resolution
    node_count = (n + 1) ** 3
    element_count = n**3
    checks: dict[str, float | int | bool] = {
        "node_count": int(len(mesh.nodes)),
        "element_count": int(len(mesh.connectivity)),
        "nodes_expected": node_count,
        "elements_expected": element_count,
        "all_node_ids_valid": bool(
            np.all(mesh.connectivity >= 1) and np.all(mesh.connectivity <= node_count)
        ),
        "eight_distinct_nodes_per_element": bool(
            np.all(np.sort(mesh.connectivity, axis=1)[:, 1:] != np.sort(mesh.connectivity, axis=1)[:, :-1])
        ),
        "all_grains_represented": bool(
            np.array_equal(np.unique(mesh.element_grain_zero_based), np.arange(grain_count))
        ),
        "elements_cover_unit_volume": float(element_count * mesh.spacing**3),
    }
    # Signed Jacobian determinant at each element centre.  For these
    # axis-aligned bricks it is h**3; computing it from shape-function
    # derivatives still catches a reversed node ordering.
    coord = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    # dN/dxi for trilinear brick at xi = eta = zeta = 0.
    derivatives = np.empty((8, 3), dtype=np.float64)
    for local, (xi, eta, zeta) in enumerate(coord):
        derivatives[local, 0] = 0.125 * xi * (1.0 + eta * coord[local, 1]) * (1.0 + zeta * coord[local, 2])
        derivatives[local, 1] = 0.125 * eta * (1.0 + xi * coord[local, 0]) * (1.0 + zeta * coord[local, 2])
        derivatives[local, 2] = 0.125 * zeta * (1.0 + xi * coord[local, 0]) * (1.0 + eta * coord[local, 1])
    min_jacobian = np.inf
    for nodes_one_based in mesh.connectivity:
        xyz = mesh.nodes[nodes_one_based - 1]
        jacobian = xyz.T @ derivatives
        min_jacobian = min(min_jacobian, float(np.linalg.det(jacobian)))
    checks["minimum_center_jacobian_determinant"] = min_jacobian
    checks["all_elements_positive_orientation"] = bool(min_jacobian > 0.0)
    required = (
        "all_node_ids_valid",
        "eight_distinct_nodes_per_element",
        "all_grains_represented",
        "all_elements_positive_orientation",
    )
    if not all(checks[name] for name in required):
        raise ValueError(f"voxel mesh validation failed: {checks}")
    return checks


def _wrap_numbers(values: Iterable[int | float], per_line: int = 16) -> list[str]:
    tokens = [str(value) for value in values]
    return [", ".join(tokens[start : start + per_line]) for start in range(0, len(tokens), per_line)]


def write_abaqus_geometry_deck(
    path: Path,
    mesh: VoxelMesh,
    angles_deg: np.ndarray,
    *,
    rve_id: str,
    morph_seed: int,
    orientation_seed: int,
    material_id: int = 11,
    orientation_name: str,
) -> None:
    """Write a deterministic geometry deck with one material per grain.

    No mechanical load or boundary condition is written in W1.  Those belong
    to M04 and must be selected only after the RVE convention is reviewed.
    A neutral, no-load step is present solely so Abaqus datacheck can process
    the mesh, sections, and UMAT interface as a complete input deck.
    Every grain still receives its own Abaqus material because the six
    UMAT constants contain its orientation and feature (grain) id; the fifth
    constant is the native Oxford material id and is 11 for every grain.
    """

    orientation_values = np.asarray(angles_deg, dtype=np.float64)
    grain_count = len(orientation_values)
    if orientation_values.shape != (grain_count, 3):
        raise ValueError("angles_deg must have shape (grain_count, 3)")
    if len(mesh.element_grain_zero_based) == 0:
        raise ValueError("mesh has no elements")
    if int(np.max(mesh.element_grain_zero_based)) >= grain_count:
        raise ValueError("orientation table does not cover every grain")
    if not all(np.isfinite(orientation_values).ravel()):
        raise ValueError("orientation values must be finite")

    lines: list[str] = [
        "*Heading",
        "** W1 reproducible three-dimensional polycrystal RVE candidate",
        f"** RVE_ID={rve_id}; orientation_set={orientation_name}",
        f"** morphology=periodic_nearest_site_voronoi; morph_seed={morph_seed}; orientation_seed={orientation_seed}",
        "** W1 geometry deck: the final step is a neutral input-processing check only; no load or boundary condition is prescribed.",
        "*Preprint, echo=NO, model=NO, history=NO, contact=NO",
        "*Part, name=RVE30",
        "*Node",
    ]
    for node_index, (x, y, z) in enumerate(mesh.nodes, start=1):
        lines.append(f"{node_index:8d}, {x:.12g}, {y:.12g}, {z:.12g}")
    lines.append("*Element, type=C3D8, elset=ALL-ELEMENTS")
    for element_index, row in enumerate(mesh.connectivity, start=1):
        lines.append(f"{element_index:8d}, " + ", ".join(f"{int(node):8d}" for node in row))

    grouped_elements: list[list[int]] = [[] for _ in range(grain_count)]
    for element_zero_based, grain_zero_based in enumerate(mesh.element_grain_zero_based):
        grouped_elements[int(grain_zero_based)].append(element_zero_based + 1)
    for grain_zero_based, element_ids in enumerate(grouped_elements):
        lines.append(f"*Elset, elset=GRAIN-{grain_zero_based + 1:02d}")
        lines.extend(_wrap_numbers(element_ids, per_line=16))

    for grain_zero_based in range(grain_count):
        lines.extend(
            [
                f"** Section: GRAIN-{grain_zero_based + 1:02d}",
                f"*Solid Section, elset=GRAIN-{grain_zero_based + 1:02d}, material=MAT-GRAIN-{grain_zero_based + 1:02d}",
                ",",
            ]
        )
    lines.extend(
        [
            "*End Part",
            "*Assembly, name=Assembly",
            "*Instance, name=RVE30-1, part=RVE30",
            "*End Instance",
            "*End Assembly",
        ]
    )
    for grain_zero_based, (phi1, big_phi, phi2) in enumerate(orientation_values, start=1):
        lines.extend(
            [
                f"** Grain {grain_zero_based}: Bunge ZXZ Euler angles in degrees; feature id {grain_zero_based}; Oxford material id {material_id}",
                f"*Material, name=MAT-GRAIN-{grain_zero_based:02d}",
                "*Depvar",
                "12",
                "*User Material, constants=6",
                f"{phi1:.12g}, {big_phi:.12g}, {phi2:.12g}, {float(grain_zero_based):.1f}, {float(material_id):.1f}, 0.0",
            ]
        )
    lines.extend(
        [
            "** Neutral step for input processing only. It prescribes no load and no boundary condition.",
            "** Mechanical paths and their boundary conditions are intentionally deferred to M04.",
            "*Step, name=W1_INPUT_CHECK_ONLY, nlgeom=YES, inc=1",
            "*Static",
            "1., 1., 1e-05, 1.",
            "*End Step",
            "** End of W1 geometry deck",
        ]
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def parse_generated_deck(path: Path) -> dict[str, object]:
    """Small independent reader for audits of the generated ASCII deck."""

    text = Path(path).read_text(encoding="ascii")
    lines = text.splitlines()
    nodes: list[tuple[int, float, float, float]] = []
    elements: list[tuple[int, list[int]]] = []
    materials: list[tuple[float, float, float, float, float, float]] = []
    section = ""
    for raw in lines:
        line = raw.strip()
        low = line.lower()
        if low.startswith("*node"):
            section = "node"
        elif low.startswith("*element"):
            section = "element"
        elif low.startswith("*user material"):
            section = "props"
        elif low.startswith("*"):
            section = ""
        elif line and not line.startswith("**"):
            fields = [item.strip() for item in line.split(",")]
            if section == "node":
                nodes.append((int(fields[0]), float(fields[1]), float(fields[2]), float(fields[3])))
            elif section == "element":
                elements.append((int(fields[0]), [int(item) for item in fields[1:]]))
            elif section == "props":
                materials.append(tuple(float(item) for item in fields[:6]))  # type: ignore[arg-type]
    return {"nodes": nodes, "elements": elements, "materials": materials}

