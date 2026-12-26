"""Render publication-oriented figures for the boundary/methodology paper."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "boundary_figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE = "#2166ac"
ORANGE = "#d6604d"
GREEN = "#1b7837"
GREY = "#777777"


def save(fig, stem):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_accuracy():
    data = json.loads(
        (ROOT / "results" / "online_consistent_v3" /
         "v3e300_online_summary.json").read_text()
    )["by_trajectory"]
    names = {
        "M_tension": "Tension", "M_compression": "Compression",
        "C_symmetric": "Symmetric", "B_variable": "Variable",
        "S_shear": "Shear", "R_rate": "Rate",
    }
    labels = [names[r["family"]] for r in data]
    pred = [r["online_increment_RMSE_MPa"] for r in data]
    persist = [r["persistence_RMSE_MPa"] for r in data]
    change = [r["relative_percent"] for r in data]
    x = np.arange(len(data))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    width = 0.36
    ax1.bar(x - width / 2, persist, width, label="Persistence", color=GREY)
    ax1.bar(x + width / 2, pred, width, label="Online-consistent GRU", color=BLUE)
    ax1.set_xticks(x, labels, rotation=20, ha="right")
    ax1.set_ylabel("Online increment RMSE (MPa)")
    ax1.set_title("A  Prediction error")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=.2)
    colors = [GREEN if v < 0 else ORANGE for v in change]
    ax2.bar(x, change, color=colors)
    ax2.axhline(0, color="black", lw=.7)
    ax2.set_xticks(x, labels, rotation=20, ha="right")
    ax2.set_ylabel("Local Newton iterations (%)")
    ax2.set_title("B  Solver effect of same predictions")
    ax2.grid(axis="y", alpha=.2)
    for i, v in enumerate(change):
        ax2.text(i, v + (0.3 if v >= 0 else -0.8), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    save(fig, "fig1_accuracy_is_not_iteration_benefit")


def figure_confirm():
    data = json.loads(
        (ROOT / "results" / "boundary_method_2026" /
         "confirmatory_summary.json").read_text()
    )
    base = data["methods"]["classical_beta050"]["baseline_local_iters"]
    methods = [
        ("classical_beta100", "Linear extrapolation, β=1.0", BLUE, "o"),
        ("classical_beta050", "Damped extrapolation, β=0.5", BLUE, "s"),
        ("neural_seed20261224", "Cosine gate, seed 24", ORANGE, "^"),
        ("neural_seed20261225", "Cosine gate, seed 25", ORANGE, "^"),
        ("neural_seed20261226", "Cosine gate, seed 26", ORANGE, "^"),
        ("neural_seed20261227", "Cosine gate, seed 27", ORANGE, "^"),
        ("neural_seed20261228", "Cosine gate, seed 28", ORANGE, "^"),
    ]
    fig, (ax, ax_direct) = plt.subplots(
        1, 2, figsize=(8.2, 3.55),
        gridspec_kw={"width_ratios": [1.42, 1.0]},
    )
    y = np.arange(len(methods))
    for i, (key, label, color, marker) in enumerate(methods):
        a = data["methods"][key]
        point = 100 * a["delta_iters"] / base
        lo, hi = [100 * v / base for v in a["bootstrap"]["trajectory_ci95"]]
        ax.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt=marker, color=color,
                    capsize=3, markersize=5, lw=1.4)
        ax.text(hi + .18, i, f"{a['delta_iters']:+,}", va="center", fontsize=7.5, color=color)
    ax.axvline(0, color="black", lw=.8)
    ax.axhspan(-.5, 1.5, color=BLUE, alpha=.06)
    ax.axhspan(1.5, 6.5, color=ORANGE, alpha=.05)
    ax.set_yticks(y, [x[1] for x in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Change in local Newton iterations vs persistence (%)")
    ax.set_title("A  Each method vs persistence")
    ax.grid(axis="x", alpha=.2)

    head = {
        row["seed"]: row
        for row in data["neural_vs_best_classical_descriptive"]
    }
    seeds = [20261224, 20261225, 20261226, 20261227, 20261228]
    direct_y = np.arange(len(seeds))
    for i, seed in enumerate(seeds):
        row = head[seed]
        point = row["neural_minus_classical_local_iters"]
        lo, hi = row["descriptive_bootstrap"]["trajectory_ci95"]
        ax_direct.errorbar(
            point, i,
            xerr=[[point - lo], [hi - point]],
            fmt="o", color=ORANGE, capsize=3, markersize=5, lw=1.4,
        )
        ax_direct.text(
            hi + 170, i, f"{point:+,}", va="center",
            fontsize=7.5, color=ORANGE,
        )
    ax_direct.axvline(0, color="black", lw=.8, ls="--")
    ax_direct.set_yticks(direct_y, [f"Seed {str(s)[-2:]}" for s in seeds])
    ax_direct.invert_yaxis()
    ax_direct.set_xlim(-5600, 7500)
    ax_direct.set_xlabel("Neural minus damped iterations\n(positive favors damping)")
    ax_direct.set_title("B  Direct paired contrasts\n(unadjusted 95% trajectory CIs)")
    ax_direct.grid(axis="x", alpha=.2)
    fig.suptitle(
        "Frozen confirmatory cohort: 20 paired completions, 154,772 baseline iterations",
        fontsize=10, y=1.01,
    )
    save(fig, "fig2_confirmatory_iteration_effects")


def figure_cost():
    boundary = ROOT / "results" / "boundary_method_2026"
    c = json.loads((boundary / "timing_classical_FV1_0861_summary.json").read_text())
    old = ROOT / "results" / "gated_online_v3"
    n = json.loads((old / "timing_fixed96_FV1_0890_summary.json").read_text())
    labels = ["Local Newton\niterations", "Process\nwall time", "OS sampled\nCPU", "Abaqus reported\nCPU"]
    classical = [
        c["local_percent"], c["metrics"]["process_wall_s"]["difference_percent"],
        c["metrics"]["standard_os_cpu_s"]["difference_percent"],
        c["metrics"]["abaqus_cpu_reported_s"]["difference_percent"],
    ]
    neural = [
        n["local_percent"], n["metrics"]["process_wall_s"]["difference_percent"],
        n["metrics"]["standard_os_cpu_s"]["difference_percent"],
        n["metrics"]["abaqus_cpu_reported_s"]["difference_percent"],
    ]
    x = np.arange(4)
    width = .36
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.bar(x - width / 2, classical, width, color=BLUE,
           label="Damped extrapolation: confirm FV1_0861")
    ax.bar(x + width / 2, neural, width, color=ORANGE,
           label="Cosine-gated GRU: development FV1_0890")
    ax.axhline(0, color="black", lw=.7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Change relative to persistence (%)")
    ax.set_title("Favorable-case timing audits: local savings do not imply end-to-end speedup")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(axis="y", alpha=.2)
    save(fig, "fig3_local_savings_and_end_to_end_cost")


if __name__ == "__main__":
    figure_accuracy()
    figure_confirm()
    figure_cost()
    print("rendered figures to", OUT)
