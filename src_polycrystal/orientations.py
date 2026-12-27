"""Crystal orientation sampling in the Bunge ZXZ convention used by Oxford UMAT.

The rotation-matrix formula mirrors ``utilities.f::Euler2ori`` in the
licensed local source copy.  Euler angles are stored in degrees with
phi1 in [0, 360), Phi in [0, 180], and phi2 in [0, 360).
"""

from __future__ import annotations

from itertools import permutations, product

import numpy as np


def rotation_from_bunge_deg(angles: np.ndarray) -> np.ndarray:
    """Return rotation matrices for an ``(n, 3)`` array of Bunge angles.

    The formula is a transcription of Oxford ``utilities.f::Euler2ori``.
    With the source convention, the returned matrix maps sample-frame
    vectors to initial-crystal-frame vectors.
    """

    values = np.asarray(angles, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[-1] != 3:
        raise ValueError("Bunge angles must have shape (n, 3)")
    phi1, big_phi, phi2 = np.deg2rad(values).T
    c1, s1 = np.cos(phi1), np.sin(phi1)
    cp, sp = np.cos(big_phi), np.sin(big_phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)
    matrices = np.empty((len(values), 3, 3), dtype=np.float64)
    matrices[:, 0, 0] = c1 * c2 - s1 * s2 * cp
    matrices[:, 1, 0] = -c1 * s2 - s1 * c2 * cp
    matrices[:, 2, 0] = s1 * sp
    matrices[:, 0, 1] = s1 * c2 + c1 * s2 * cp
    matrices[:, 1, 1] = -s1 * s2 + c1 * c2 * cp
    matrices[:, 2, 1] = -c1 * sp
    matrices[:, 0, 2] = s2 * sp
    matrices[:, 1, 2] = c2 * sp
    matrices[:, 2, 2] = cp
    return matrices


def bunge_from_rotation_deg(matrices: np.ndarray) -> np.ndarray:
    """Invert :func:`rotation_from_bunge_deg`, handling gimbal limits."""

    values = np.asarray(matrices, dtype=np.float64)
    if values.ndim == 2:
        values = values[None, :, :]
    if values.ndim != 3 or values.shape[1:] != (3, 3):
        raise ValueError("rotation matrices must have shape (n, 3, 3)")
    out = np.empty((len(values), 3), dtype=np.float64)
    for index, matrix in enumerate(values):
        sin_phi = float(np.hypot(matrix[2, 0], matrix[2, 1]))
        big_phi = float(np.arctan2(sin_phi, matrix[2, 2]))
        if sin_phi > 1.0e-12:
            phi1 = float(np.arctan2(matrix[2, 0], -matrix[2, 1]))
            phi2 = float(np.arctan2(matrix[0, 2], matrix[1, 2]))
        elif matrix[2, 2] > 0.0:
            # Phi = 0: only phi1 + phi2 is observable.  Fix phi2 = 0 as
            # Oxford's ori2Euler does for the exact identity.
            phi1 = float(np.arctan2(matrix[0, 1], matrix[0, 0]))
            phi2 = 0.0
        else:
            # Phi = pi: only phi1 - phi2 is observable.  Fix phi2 = 0.
            phi1 = float(np.arctan2(matrix[0, 1], matrix[0, 0]))
            phi2 = 0.0
        out[index] = np.rad2deg([phi1, big_phi, phi2])
    # Modulo 360 is the identity for an angle already in [0, 360); using
    # remainder also maps a rounded -0.0 to +0.0 in serialized tables.
    out[:, 0] = np.mod(out[:, 0], 360.0)
    out[:, 2] = np.mod(out[:, 2], 360.0)
    out[np.abs(out) < 5.0e-14] = 0.0
    return out


def rotation_vector_to_matrix(vectors: np.ndarray) -> np.ndarray:
    """Map rotation vectors (axis times angle, radians) to SO(3) matrices."""

    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[-1] != 3:
        raise ValueError("rotation vectors must have shape (n, 3)")
    matrices = np.empty((len(values), 3, 3), dtype=np.float64)
    for index, vector in enumerate(values):
        x, y, z = vector
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        theta2 = float(np.dot(vector, vector))
        theta = float(np.sqrt(theta2))
        if theta < 1.0e-8:
            a = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
            b = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0
        else:
            a = float(np.sin(theta) / theta)
            b = float((1.0 - np.cos(theta)) / theta2)
        matrices[index] = np.eye(3) + a * skew + b * (skew @ skew)
    return matrices


def cubic_symmetry_matrices() -> np.ndarray:
    """Return the 24 proper rotations of the cubic point group."""

    group: list[np.ndarray] = []
    for permutation in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            matrix = np.zeros((3, 3), dtype=np.float64)
            for row, column in enumerate(permutation):
                matrix[row, column] = signs[row]
            if np.linalg.det(matrix) > 0.5:
                group.append(matrix)
    assert len(group) == 24
    return np.stack(group)


_CUBIC_GROUP = cubic_symmetry_matrices()


def cubic_misorientation_deg(matrices: np.ndarray) -> np.ndarray:
    """Minimum rotation angle to the identity over cubic crystal symmetry."""

    values = np.asarray(matrices, dtype=np.float64)
    if values.ndim == 2:
        values = values[None, :, :]
    # Orientations are equivalent under right multiplication by a crystal
    # symmetry operation.  The cubic group is closed under transpose.
    equivalent = np.einsum("nij,mjk->nmik", values, _CUBIC_GROUP)
    traces = np.trace(equivalent, axis1=2, axis2=3)
    cosines = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    return np.rad2deg(np.arccos(np.max(cosines, axis=1)))


def _haar_angles(rng: np.random.Generator, count: int) -> np.ndarray:
    """Independent Haar-uniform Bunge angles.

    phi1 and phi2 are uniform on [0, 360) and cos(Phi) is uniform on
    [-1, 1], which is the exact Haar measure for ZXZ Euler angles.
    """

    phi1 = rng.random(count) * 360.0
    cos_phi = rng.uniform(-1.0, 1.0, count)
    phi2 = rng.random(count) * 360.0
    return np.column_stack((phi1, np.rad2deg(np.arccos(cos_phi)), phi2))


def sample_uniform_so3(count: int, seed: int) -> dict[str, np.ndarray]:
    """Sample one untextured orientation set."""

    if count < 1:
        raise ValueError("count must be positive")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    angles = _haar_angles(rng, count)
    return {"angles_deg": angles, "cube_component": np.zeros(count, dtype=bool)}


def sample_weak_cube(
    count: int,
    seed: int,
    *,
    cube_fraction: float,
    sigma_rad: float,
) -> dict[str, np.ndarray]:
    """Sample a weak cube-textured candidate on SO(3).

    Each orientation is independent.  With probability ``cube_fraction`` it
    is generated as ``R = exp(skew(r))`` around the identity cube
    orientation, where the three components of ``r`` are independent
    zero-mean normals with standard deviation ``sigma_rad``.  Otherwise it
    is Haar uniform.  This deliberately simple, fully specified candidate is
    a texture-sensitivity set; it is not a fit to measured EBSD data.
    """

    if count < 1:
        raise ValueError("count must be positive")
    if not 0.0 <= cube_fraction <= 1.0:
        raise ValueError("cube_fraction must be in [0, 1]")
    if sigma_rad <= 0.0:
        raise ValueError("sigma_rad must be positive")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    cube_component = rng.random(count) < float(cube_fraction)
    angles = _haar_angles(rng, count)
    count_cube = int(np.count_nonzero(cube_component))
    if count_cube:
        rotation_vectors = rng.normal(0.0, sigma_rad, size=(count_cube, 3))
        cube_matrices = rotation_vector_to_matrix(rotation_vectors)
        angles[cube_component] = bunge_from_rotation_deg(cube_matrices)
    return {"angles_deg": angles, "cube_component": cube_component}


def orientation_diagnostics(angles_deg: np.ndarray) -> dict[str, float | list[float]]:
    """Summarize orientation spread using proper rotations and cubic symmetry."""

    matrices = rotation_from_bunge_deg(angles_deg)
    misorientation = cubic_misorientation_deg(matrices)
    return {
        "n": int(len(misorientation)),
        "misorientation_to_cube_mean_deg": float(np.mean(misorientation)),
        "misorientation_to_cube_median_deg": float(np.median(misorientation)),
        "misorientation_to_cube_min_deg": float(np.min(misorientation)),
        "misorientation_to_cube_max_deg": float(np.max(misorientation)),
        "phi1_min_deg": float(np.min(angles_deg[:, 0])),
        "phi1_max_deg": float(np.max(angles_deg[:, 0])),
        "Phi_min_deg": float(np.min(angles_deg[:, 1])),
        "Phi_max_deg": float(np.max(angles_deg[:, 1])),
        "phi2_min_deg": float(np.min(angles_deg[:, 2])),
        "phi2_max_deg": float(np.max(angles_deg[:, 2])),
    }

