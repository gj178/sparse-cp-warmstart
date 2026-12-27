"""W4/W5 initial mesh-study figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_mesh_study(output_dir: Path, analysis: dict[str, Any], stem: Path) -> None:
    levels = ["coarse", "medium", "fine"]
    colors = {"coarse": "#d95f02", "medium": "#1b9e77", "fine": "#386cb0"}
    odb = {level: __import__("json").loads((output_dir / f"pbc_{level if level != 'coarse' else 'coarse'}30_tension_odb.json").read_text(encoding="utf-8")) for level in levels}
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    curves = {}
    for level in levels:
        h = odb[level]["history"]
        u = np.asarray(h["macro_reference_U"], dtype=float)
        rf = np.asarray(h["macro_reference_RF_same_order"], dtype=float)
        curves[level] = (u[:, 0], rf[:, 0])
        axes[0, 0].plot(u[:, 0], rf[:, 0], marker="o", markersize=2.4, linewidth=1.6, color=colors[level], label=f"{level} N={ {'coarse': 12, 'medium': 18, 'fine': 24}[level] }")
    axes[0, 0].set_title("Periodic tension: generalized axial reaction")
    axes[0, 0].set_xlabel(r"macro axial jump $H_{xx}$")
    axes[0, 0].set_ylabel("reference-node RF1")
    axes[0, 0].grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)

    grid = np.linspace(0.0, curves["fine"][0][-1], 401)
    fine = np.interp(grid, *curves["fine"])
    for level in ("coarse", "medium"):
        difference = np.interp(grid, *curves[level]) - fine
        axes[0, 1].plot(grid, difference / abs(curves["fine"][1][-1]) * 100.0, linewidth=1.8, color=colors[level], label=f"{level} - fine")
    axes[0, 1].axhline(0.0, color="#333333", linewidth=0.8)
    axes[0, 1].set_title("Global curve difference from fine grid")
    axes[0, 1].set_xlabel(r"macro axial jump $H_{xx}$")
    axes[0, 1].set_ylabel("difference / |fine final RF1| (%)")
    axes[0, 1].grid(alpha=0.2)
    axes[0, 1].legend(frameon=False)

    metric_names = [("mean_pointwise_mises_MPa", "mean Mises"), ("p95_pointwise_mises", "p95 Mises"), ("p99_pointwise_mises", "p99 Mises"), ("max_pointwise_mises", "max Mises"), ("mean_abs_sdv", "mean |SDV|"), ("max_abs_sdv", "max |SDV|")]
    x = np.arange(len(metric_names))
    width = 0.36
    for offset, level in zip((-width / 2, width / 2), ("coarse", "medium")):
        rel = [analysis["comparisons"][f"{level}_vs_fine"]["final_local"][name]["relative_difference_percent"] for name, _ in metric_names]
        axes[1, 0].bar(x + offset, rel, width, color=colors[level], label=f"{level} vs fine")
    axes[1, 0].axhline(0.0, color="#333333", linewidth=0.8)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([label for _, label in metric_names], rotation=22, ha="right", fontsize=8)
    axes[1, 0].set_ylabel("relative difference from fine (%)")
    axes[1, 0].set_title("Final local metrics: raw mesh sensitivity")
    axes[1, 0].grid(axis="y", alpha=0.2)
    axes[1, 0].legend(frameon=False)

    elements = [row["elements"] for row in analysis["meshes"]]
    cpu = [row["abaqus_cpu_s"] for row in analysis["meshes"]]
    wall = [row["abaqus_wallclock_s"] for row in analysis["meshes"]]
    xp = np.arange(len(levels))
    axes[1, 1].bar(xp - 0.18, cpu, 0.36, color="#5e3c99", label="Abaqus reported CPU")
    axes[1, 1].bar(xp + 0.18, wall, 0.36, color="#e66101", label="reported wallclock")
    for index, (c, w) in enumerate(zip(cpu, wall)):
        axes[1, 1].text(index - 0.18, c + 3, f"{c:.0f}", ha="center", fontsize=7)
        axes[1, 1].text(index + 0.18, w + 3, f"{w:.0f}", ha="center", fontsize=7)
    axes[1, 1].set_xticks(xp)
    axes[1, 1].set_xticklabels([f"{level}\n{e:,} el." for level, e in zip(levels, elements)])
    axes[1, 1].set_ylabel("seconds")
    axes[1, 1].set_title("Single offline runs (planning only; not benchmark)")
    axes[1, 1].grid(axis="y", alpha=0.2)
    axes[1, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("W4/W5 initial mesh study | 30 grains | periodic macro-strain tension | raw observations pending R2 gate review", fontsize=11.5)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Creator": "polycrystal_w45 builder", "CreationDate": None, "ModDate": None})
    plt.close(fig)

