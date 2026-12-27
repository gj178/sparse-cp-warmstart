"""W2 candidate-matrix figure rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


def render_candidate_matrix(
    labels_by_candidate: Mapping[str, np.ndarray],
    rows: list[dict[str, Any]],
    stem: Path,
) -> None:
    """Render the mid-plane of all nine candidates in grain-count x mesh order."""

    grain_counts = sorted({int(row["grain_count"]) for row in rows})
    levels = ["coarse", "medium", "fine"]
    lookup = {(int(row["grain_count"]), str(row["level"])): row for row in rows}
    fig, axes = plt.subplots(len(grain_counts), len(levels), figsize=(11.4, 10.2), constrained_layout=True)
    for row_index, grain_count in enumerate(grain_counts):
        colors = plt.get_cmap("turbo")(np.linspace(0.02, 0.98, grain_count))
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(np.arange(-0.5, grain_count + 0.5, 1.0), grain_count)
        for column_index, level in enumerate(levels):
            record = lookup[(grain_count, level)]
            labels = labels_by_candidate[str(record["candidate_id"])]
            n = labels.shape[0]
            plane = labels[:, :, n // 2].T
            axis = axes[row_index, column_index]
            axis.imshow(
                plane,
                origin="lower",
                extent=(0, 1, 0, 1),
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
                aspect="equal",
            )
            axis.set_title(
                f"{level} N={n} | {int(record['elements']):,} C3D8\n"
                f"voxels/grain {int(record['voxels_min'])}-{int(record['voxels_max'])}, changed {int(record['unique_voxels_changed'])}",
                fontsize=8.7,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            if column_index == 0:
                axis.set_ylabel(f"{grain_count} grains\n(y)", fontsize=10)
            if row_index == len(grain_counts) - 1:
                axis.set_xlabel("x")
    fig.suptitle(
        "M03 W2 candidate matrix | repaired periodic Voronoi voxels | mid-plane grain maps | seed 20261227",
        fontsize=12,
    )
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(
        stem.with_suffix(".pdf"),
        metadata={"Creator": "polycrystal_w2 builder", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

