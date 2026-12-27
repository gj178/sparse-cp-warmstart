"""Figures for W3 displacement loading histories."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .w3_displacement import effective_displacements


def render_loading_paths(
    paths: list[Mapping[str, Any]],
    amplitudes: Mapping[str, Mapping[str, Any]],
    stem: Path,
) -> None:
    """Plot the four normalized-prescribed displacement histories."""

    time = np.linspace(0.0, 1.0, 201)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), constrained_layout=True)
    colors = {"W3_TENSION": "#2166ac", "W3_COMPRESSION": "#b2182b", "W3_SHEAR": "#1b7837", "W3_NONPROP_CYCLE": "#6a3d9a"}
    for axis, path in zip(axes.flat, paths):
        path_id = str(path["id"])
        relevant = [
            (str(item["set"]), int(item["dof"]))
            for item in path["prescriptions"]
            if item.get("amplitude") is not None
        ]
        for set_name, dof in relevant:
            history = []
            for t in time:
                rows = effective_displacements(path, amplitudes, float(t))
                match = next(row for row in rows if row["set"] == set_name and row["dof"] == dof)
                history.append(float(match["value"]))
            axis.plot(time, history, linewidth=2.0, label=f"{set_name}, U{dof}")
        axis.axhline(0.0, color="#444444", linewidth=0.7)
        axis.axvline(0.0, color="#444444", linewidth=0.7)
        axis.grid(alpha=0.2)
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("normalized path time t / t_end")
        axis.set_ylabel("prescribed displacement (unit-cube length units)")
        family = str(path["family"]).replace("_", " ")
        axis.set_title(f"{path_id} | {family}", fontsize=10, color=colors.get(path_id, "#222222"))
        if len(relevant) > 1:
            axis.legend(frameon=False, fontsize=8)
    fig.suptitle("W3 provisional displacement loading paths | amplitudes are not frozen final protocols", fontsize=12)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(
        stem.with_suffix(".pdf"),
        metadata={"Creator": "polycrystal_w3 builder", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

