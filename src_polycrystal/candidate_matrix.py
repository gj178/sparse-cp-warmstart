"""M03/W2 candidate morphology generation with deterministic voxel repair.

The W1 generator accepts only raw nearest-site Voronoi voxelisations whose
grains are already face-connected.  For the larger 30/60/100-grain matrix a
raw voxelisation can contain tiny satellite fragments.  This module repairs
only those fragments: the largest component of each grain is retained and
each satellite is assigned to the neighboring grain with which it shares the
most faces (ties to lower id).  Every moved voxel joins a face neighbor, so
the operation is deterministic and strictly reduces the number of
disconnected components.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .rve import Morphology, periodic_face_components, periodic_voronoi_labels


@dataclass(frozen=True)
class RepairedMorphology:
    morphology: Morphology
    raw_labels: np.ndarray
    raw_extra_components: int
    relocation_events: int
    moved_voxels: int
    unique_voxels_changed: int
    repair_passes: int
    moved_by_grain: dict[int, int]


def _component_cells(labels: np.ndarray, grain: int) -> list[list[tuple[int, int, int]]]:
    n = labels.shape[0]
    unseen = {(int(i), int(j), int(k)) for i, j, k in np.argwhere(labels == grain)}
    components: list[list[tuple[int, int, int]]] = []
    while unseen:
        seed = unseen.pop()
        queue: deque[tuple[int, int, int]] = deque([seed])
        cells = [seed]
        while queue:
            i, j, k = queue.popleft()
            for axis in range(3):
                for step in (-1, 1):
                    point = [i, j, k]
                    point[axis] = (point[axis] + step) % n
                    neighbor = (point[0], point[1], point[2])
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        queue.append(neighbor)
                        cells.append(neighbor)
        components.append(cells)
    # Largest body first; coordinates provide a stable deterministic tie-break.
    components.sort(key=lambda cells: (-len(cells), tuple(sorted(cells))))
    return components


def repair_disconnected_fragments(raw_labels: np.ndarray, grain_count: int) -> RepairedMorphology:
    """Return a face-connected voxel partition on the periodic torus."""

    labels = np.asarray(raw_labels, dtype=np.int32).copy()
    if labels.ndim != 3 or len(set(labels.shape)) != 1:
        raise ValueError("raw_labels must be cubic")
    n = labels.shape[0]
    raw_present, raw_counts = np.unique(labels, return_counts=True)
    if not np.array_equal(raw_present, np.arange(grain_count)):
        raise ValueError("raw morphology is missing at least one grain")
    raw_extra = sum(len(_component_cells(labels, grain)) - 1 for grain in range(grain_count))
    moved_total = 0
    relocation_events = 0
    moved_by_grain: dict[int, int] = defaultdict(int)
    passes = 0
    # Every reassignment removes one satellite component, so the loop cannot
    # exceed raw_extra successful moves.  Re-scan after each grain because a
    # moved fragment joins its receiver's component and can affect later ties.
    while True:
        changed = False
        passes += 1
        for grain in range(grain_count):
            components = _component_cells(labels, grain)
            if len(components) <= 1:
                continue
            for component in components[1:]:
                votes: dict[int, int] = defaultdict(int)
                for i, j, k in component:
                    for axis in range(3):
                        for step in (-1, 1):
                            point = [i, j, k]
                            point[axis] = (point[axis] + step) % n
                            neighbor_grain = int(labels[point[0], point[1], point[2]])
                            if neighbor_grain != grain:
                                votes[neighbor_grain] += 1
                if not votes:
                    raise RuntimeError("a disconnected component has no neighboring grain")
                target = min(votes, key=lambda candidate: (-votes[candidate], candidate))
                for i, j, k in component:
                    labels[i, j, k] = target
                moved_total += len(component)
                relocation_events += 1
                moved_by_grain[grain + 1] += len(component)
                changed = True
            if changed:
                # Re-evaluate all grains from the top after this deterministic
                # repair; the number of components strictly decreases.
                break
        if not changed:
            break
    moved_by_grain = {key: int(value) for key, value in moved_by_grain.items()}
    # One relocation can remove more than one raw extra component when it
    # joins a receiver whose own satellite is already attached to that
    # receiver's main body.  Each event strictly reduces the component count,
    # so the event count is bounded by, but need not equal, raw_extra.
    if (raw_extra == 0 and relocation_events != 0) or (
        raw_extra > 0 and not 1 <= relocation_events <= raw_extra
    ):
        raise AssertionError(f"inconsistent repair events {relocation_events} for {raw_extra} extra components")
    for grain in range(grain_count):
        components = periodic_face_components(labels, grain)
        if len(components) != 1:
            raise AssertionError(f"repair failed for grain {grain + 1}: {components}")
    sites = np.empty((grain_count, 3), dtype=np.float64)
    # Sites are not needed by repair itself but are copied by the caller via
    # the returned labels; a zero placeholder keeps Morphology validation out
    # of this low-level function.  Callers construct the final Morphology.
    return RepairedMorphology(
        morphology=Morphology(n, np.zeros((grain_count, 3), dtype=np.float64), labels),
        raw_labels=np.asarray(raw_labels, dtype=np.int32),
        raw_extra_components=int(raw_extra),
        relocation_events=int(relocation_events),
        moved_voxels=int(moved_total),
        unique_voxels_changed=int(np.count_nonzero(labels != raw_labels)),
        repair_passes=int(passes),
        moved_by_grain=moved_by_grain,
    )


def generate_repaired_morphology(grain_count: int, resolution: int, seed: int) -> RepairedMorphology:
    """Draw sites with the common PCG64 rule, assign voxels, and repair."""

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    sites = rng.random((grain_count, 3))
    raw = periodic_voronoi_labels(resolution, sites)
    base = repair_disconnected_fragments(raw, grain_count)
    return RepairedMorphology(
        morphology=Morphology(resolution, sites, base.morphology.labels),
        raw_labels=base.raw_labels,
        raw_extra_components=base.raw_extra_components,
        relocation_events=base.relocation_events,
        moved_voxels=base.moved_voxels,
        unique_voxels_changed=base.unique_voxels_changed,
        repair_passes=base.repair_passes,
        moved_by_grain=base.moved_by_grain,
    )

