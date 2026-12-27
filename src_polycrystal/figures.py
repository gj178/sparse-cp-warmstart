"""Static figures for the week-1 RVE and orientation candidate records."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from .orientations import rotation_from_bunge_deg


def _save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    # Suppress Matplotlib's wall-clock CreationDate so rebuilding the W1
    # evidence produces byte-identical PDFs and therefore one manifest hash.
    fig.savefig(
        stem.with_suffix(".pdf"),
        metadata={"Creator": "polycrystal_w1 builder", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def render_morphology(labels: np.ndarray, stem: Path, *, grain_count: int, seed: int) -> None:
    """Render three orthogonal periodic sections and the voxel-count spectrum."""

    n = labels.shape[0]
    colors = plt.get_cmap("turbo")(np.linspace(0.02, 0.98, grain_count))
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, grain_count + 0.5, 1.0), grain_count)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.0), constrained_layout=True)
    planes = [
        (labels[:, :, n // 2].T, f"x-y section at z = {(n // 2 + 0.5) / n:.2f}", "x", "y"),
        (labels[:, n // 2, :].T, f"x-z section at y = {(n // 2 + 0.5) / n:.2f}", "x", "z"),
        (labels[n // 2, :, :].T, f"y-z section at x = {(n // 2 + 0.5) / n:.2f}", "y", "z"),
    ]
    for axis, (plane, title, xlabel, ylabel) in zip(axes.flat[:3], planes):
        image = axis.imshow(
            plane,
            origin="lower",
            extent=(0.0, 1.0, 0.0, 1.0),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_xticks(np.linspace(0, 1, n + 1), minor=False)
        axis.set_yticks(np.linspace(0, 1, n + 1), minor=False)
        axis.grid(color="white", linewidth=0.35, alpha=0.35)
        axis.tick_params(labelbottom=False, labelleft=False, length=2)
    counts = np.bincount(labels.ravel(), minlength=grain_count)
    order = np.arange(1, grain_count + 1)
    bars = axes.flat[3].bar(order, counts, color=colors, edgecolor="#20242a", linewidth=0.35)
    axes.flat[3].axhline(counts.mean(), color="#20242a", linewidth=1.0, linestyle="--", label=f"mean = {counts.mean():.2f}")
    axes.flat[3].set_xlim(0.25, grain_count + 0.75)
    axes.flat[3].set_xticks(range(1, grain_count + 1, 2))
    axes.flat[3].set_xlabel("grain id")
    axes.flat[3].set_ylabel("C3D8 elements (unit-cell voxels)")
    axes.flat[3].set_title(f"Discrete grain volumes; range {counts.min()}-{counts.max()} voxels", fontsize=10)
    axes.flat[3].grid(axis="y", alpha=0.2)
    axes.flat[3].legend(frameon=False, loc="upper right")
    # Keep a compact color key readable without covering the data.
    for bar, count in zip(bars, counts):
        if count <= 20 or count >= 45:
            axes.flat[3].text(bar.get_x() + bar.get_width() / 2, count + 0.8, str(int(count)), ha="center", va="bottom", fontsize=6.5)
    fig.suptitle(
        f"30-grain periodic Voronoi voxel RVE | 10 x 10 x 10 C3D8 | morphology seed {seed}",
        fontsize=12,
    )
    _save(fig, stem)


def _pole_vectors(family: str) -> np.ndarray:
    if family == "001":
        raw = np.eye(3)
        return np.vstack((raw, -raw))
    if family == "011":
        vectors = []
        for position in range(3):
            fixed = [value for value in range(3) if value != position]
            vector = np.zeros(3)
            vector[position] = 1.0
            vector[fixed[0]] = 1.0
            vectors.append(vector / np.sqrt(2.0))
        raw = np.array(vectors)
        return np.vstack((raw, -raw))
    if family == "111":
        raw = np.array(list(product((-1.0, 1.0), repeat=3)), dtype=np.float64) / np.sqrt(3.0)
        return raw
    raise ValueError(f"unknown cubic pole family: {family}")


def _pole_points(matrices: np.ndarray, family: str) -> np.ndarray:
    """Return equal-area projected stereographic poles in the sample frame."""

    crystal_poles = _pole_vectors(family)
    points: list[np.ndarray] = []
    for matrix in matrices:
        sample_vectors = crystal_poles @ matrix  # row-vector form of R.T @ pole
        keep = sample_vectors[:, 2] >= -1.0e-12
        upper = sample_vectors[keep]
        # Lambert azimuthal equal-area projection, unit disk.
        points.append(upper[:, :2] / np.sqrt(np.clip(1.0 + upper[:, 2:3], 1.0e-15, 2.0)))
    return np.vstack(points) if points else np.empty((0, 2))


def _draw_pole(axis: plt.Axes, matrices: np.ndarray, cube_flags: np.ndarray, family: str, color_cube: bool) -> None:
    circle = plt.Circle((0.0, 0.0), 1.0, fill=False, color="#222222", linewidth=0.9)
    axis.add_patch(circle)
    axis.axhline(0.0, color="#777777", linewidth=0.45)
    axis.axvline(0.0, color="#777777", linewidth=0.45)
    if color_cube:
        indices = np.arange(len(matrices))
        background = indices[~cube_flags]
        cube = indices[cube_flags]
        if len(background):
            pts = _pole_points(matrices[background], family)
            axis.scatter(pts[:, 0], pts[:, 1], s=12, c="#2369bd", alpha=0.57, edgecolors="none")
        if len(cube):
            pts = _pole_points(matrices[cube], family)
            axis.scatter(pts[:, 0], pts[:, 1], s=15, c="#e06c00", alpha=0.82, edgecolors="none")
    else:
        pts = _pole_points(matrices, family)
        axis.scatter(pts[:, 0], pts[:, 1], s=12, c="#2369bd", alpha=0.57, edgecolors="none")
    axis.set_xlim(-1.06, 1.06)
    axis.set_ylim(-1.06, 1.06)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(f"{{{family}}} poles", fontsize=10)


def render_orientations(
    uniform_angles: np.ndarray,
    uniform_cube: np.ndarray,
    weak_angles: np.ndarray,
    weak_cube: np.ndarray,
    stem: Path,
) -> None:
    """Render Euler-angle scatter and equal-area pole figures for both sets."""

    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.1), constrained_layout=True)
    entries = [
        ("A | Haar-uniform SO(3)", uniform_angles, uniform_cube, False),
        ("B | weak-cube mixture", weak_angles, weak_cube, True),
    ]
    for row, (title, angles, flags, color_cube) in enumerate(entries):
        ax = axes[row, 0]
        if color_cube:
            ax.scatter(angles[~flags, 0], angles[~flags, 1], s=30, c="#2369bd", alpha=0.8, label="Haar background")
            ax.scatter(angles[flags, 0], angles[flags, 1], s=34, c="#e06c00", alpha=0.92, label="cube-modulated")
            ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        else:
            ax.scatter(angles[:, 0], angles[:, 1], s=30, c="#2369bd", alpha=0.8)
        ax.set_xlim(0, 360)
        ax.set_ylim(0, 180)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_yticks([0, 45, 90, 135, 180])
        ax.set_xlabel(r"$\varphi_1$ (deg)")
        ax.set_ylabel(r"$\Phi$ (deg)")
        ax.grid(alpha=0.18)
        ax.set_title(f"{title}\nEuler sections (N=30)", fontsize=10)
        matrices = rotation_from_bunge_deg(angles)
        for column, family in enumerate(("001", "011", "111"), start=1):
            _draw_pole(axes[row, column], matrices, flags, family, color_cube)
    fig.suptitle(
        "Two predeclared orientation candidates on the same 30-grain morphology | equal-area pole figures",
        fontsize=12,
    )
    _save(fig, stem)

