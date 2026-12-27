"""Periodic Voronoi voxel morphology for the week-1 grain candidate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Morphology:
    """Site-based periodic grain assignment on a structured voxel grid."""

    resolution: int
    sites: np.ndarray
    labels: np.ndarray


def generate_sites(grain_count: int, seed: int) -> np.ndarray:
    """Draw i.i.d. uniform nucleation sites in the unit periodic cube."""

    if grain_count < 1:
        raise ValueError("grain_count must be positive")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    return rng.random((grain_count, 3))


def periodic_voronoi_labels(resolution: int, sites: np.ndarray) -> np.ndarray:
    """Assign voxels to nearest sites under cubic periodic minimum image.

    Each array entry ``labels[ix, iy, iz]`` belongs to the element with its
    lower corner at ``(ix, iy, iz) / resolution``.  Sites are not relaxed
    after assignment; this is a direct periodic nearest-site tessellation.
    """

    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    points = np.asarray(sites, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("sites must have shape (grain_count, 3)")
    if np.any(~np.isfinite(points)) or np.any(points < 0.0) or np.any(points >= 1.0):
        raise ValueError("sites must be finite and in the half-open unit cube")
    grid = (np.arange(resolution, dtype=np.float64) + 0.5) / resolution
    centers = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    delta = centers[:, :, :, None, :] - points[None, None, None, :, :]
    delta -= np.rint(delta)
    distance_squared = np.sum(delta * delta, axis=-1)
    return np.argmin(distance_squared, axis=-1).astype(np.int32)


def periodic_face_components(labels: np.ndarray, grain_zero_based: int) -> list[int]:
    """Return voxel counts of face-connected components on the periodic torus.

    Only the six face-neighboring moves are connectivity, because share-edge
    or corner-only voxel contacts do not make a load-bearing grain body.
    """

    array = np.asarray(labels)
    if array.ndim != 3 or len(set(array.shape)) != 1:
        raise ValueError("labels must be a cubic 3-D array")
    n = array.shape[0]
    unseen = set((int(i), int(j), int(k)) for i, j, k in np.argwhere(array == grain_zero_based))
    component_sizes: list[int] = []
    while unseen:
        seed = unseen.pop()
        queue: deque[tuple[int, int, int]] = deque([seed])
        size = 0
        while queue:
            i, j, k = queue.popleft()
            size += 1
            for axis in range(3):
                for step in (-1, 1):
                    point = [i, j, k]
                    point[axis] = (point[axis] + step) % n
                    neighbor = (point[0], point[1], point[2])
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        queue.append(neighbor)
        component_sizes.append(size)
    return component_sizes


def build_morphology(grain_count: int, resolution: int, seed: int) -> Morphology:
    sites = generate_sites(grain_count, seed)
    labels = periodic_voronoi_labels(resolution, sites)
    present, counts = np.unique(labels, return_counts=True)
    expected = np.arange(grain_count)
    if not np.array_equal(present, expected):
        missing = np.setdiff1d(expected, present).tolist()
        raise ValueError(
            "morphology candidate has empty grains "
            f"{missing}; change the declared morphology seed or resolution"
        )
    if int(counts.sum()) != resolution**3:
        raise AssertionError("voxel partition does not cover the grid exactly")
    disconnected = []
    for grain in expected:
        components = periodic_face_components(labels, int(grain))
        if len(components) != 1:
            disconnected.append({"grain_id": int(grain) + 1, "component_voxel_counts": components})
    if disconnected:
        raise ValueError(
            "morphology candidate has grains disconnected under periodic face adjacency: "
            f"{disconnected}; change the declared morphology seed or resolution"
        )
    return Morphology(resolution=resolution, sites=sites, labels=labels)


def grain_statistics(morphology: Morphology) -> list[dict[str, float | int]]:
    """Return ordered per-grain counts, volume fractions, and site data."""

    grain_count = len(morphology.sites)
    counts = np.bincount(morphology.labels.ravel(), minlength=grain_count)
    total = int(counts.sum())
    rows: list[dict[str, float | int]] = []
    for grain in range(grain_count):
        rows.append(
            {
                "grain_id": grain + 1,
                "site_x": float(morphology.sites[grain, 0]),
                "site_y": float(morphology.sites[grain, 1]),
                "site_z": float(morphology.sites[grain, 2]),
                "element_count": int(counts[grain]),
                "volume_fraction": float(counts[grain] / total),
            }
        )
    return rows


def interface_statistics(morphology: Morphology) -> dict[str, float | int]:
    """Count periodic voxel faces that separate unlike grains.

    A voxel face has area ``h**2`` on the unit cube.  The three positive
    directions are rolled periodically, so a face crossing a cube boundary
    is counted exactly once.  Grain-boundary area is the total area of those
    unlike faces; ``grain_boundary_face_fraction`` divides by all interior
    and periodic faces in the three directions.
    """

    labels = morphology.labels
    total_faces = 0
    boundary_faces = 0
    for axis in range(3):
        neighbor = np.roll(labels, shift=-1, axis=axis)
        unlike = labels != neighbor
        boundary_faces += int(np.count_nonzero(unlike))
        total_faces += int(labels.size)
    spacing = 1.0 / morphology.resolution
    return {
        "face_area": spacing * spacing,
        "boundary_face_count": boundary_faces,
        "total_face_pair_count": total_faces,
        "grain_boundary_face_fraction": boundary_faces / total_faces,
        "grain_boundary_area_on_unit_cube": boundary_faces * spacing * spacing,
    }

