"""Render summary figures for the sparse-residual follow-up study."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript/sparse_residual_figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREEN, GREY = "#2166ac", "#d6604d", "#1b7837", "#777777"


def save(fig, stem):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    s = json.loads((ROOT / "results/sparse_residual_2026/summary.json").read_text())
    d = s["development"]
    base = d["base_selection_local_iters"]
    persistence = 154772
    names = [
        ("classic_beta025", "Fixed β=.25", "Fixed .25"),
        ("classic_beta050", "Fixed β=.50", "Fixed .50"),
        ("classic_beta075", "Fixed β=.75", "Fixed .75"),
        ("classic_beta100", "Fixed β=1", "Fixed 1"),
        ("classic_cos_power050", "β=.5 cos⁴", "cos power"),
        ("classic_step_size004", "Step-scaled", "step-scaled"),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.2, 1]})
    vals = [100 * (base[k] - persistence) / persistence for k, _, _ in names]
    colors = [GREY] * 5 + [GREEN]
    a.bar(np.arange(6), vals, color=colors)
    a.axhline(0, color="black", lw=.7)
    a.set_xticks(np.arange(6), [x[2] for x in names], rotation=25, ha="right")
    a.set_ylabel("Change vs persistence (%)")
    a.set_title("A  Development classical-rule selection")
    a.set_ylim(-5.55, .3)
    a.grid(axis="y", alpha=.2)
    for i, v in enumerate(vals):
        a.text(i, v - .12, f"{v:.2f}", ha="center", va="top", fontsize=7)

    strong = base["classic_step_size004"]
    alpha_labels = ["α=.25", "α=.50", "α=.75", "α=1"]
    ungated_keys = [f"res_step004_alpha{x}" for x in ["025", "050", "075", "100"]]
    gated_keys = [f"gate090_alpha{x}" for x in ["025", "050", "075", "100"]]
    u = [100 * (d["residual_alpha_local_iters"][k] - strong) / strong for k in ungated_keys]
    g = [100 * (d["utility_gate_local_iters"][k] - strong) / strong for k in gated_keys]
    x = np.arange(4)
    b.bar(x - .18, u, .36, color=ORANGE, label="Event c≤.99")
    b.bar(x + .18, g, .36, color=GREEN, label="Risk gate c≤.90")
    b.axhline(0, color="black", lw=.7)
    b.set_xticks(x, alpha_labels)
    b.set_ylabel("Change vs step-scaled base (%)")
    b.set_title("B  Residual scale and utility gate")
    b.legend(frameon=False)
    b.grid(axis="y", alpha=.2)
    save(fig, "fig1_development_selection")

    final = s["final"]
    comp = {x["method"]: x for x in final["comparisons_vs_persistence"]}
    methods = [
        ("persistence", "Persistence", GREY),
        ("classical_beta050", "Fixed β=.5", BLUE),
        ("classical_step004", "Step-scaled base", BLUE),
        ("gru_unconditional", "GRU, every state", ORANGE),
        ("gru_cos099", "Gated GRU, c≤.99", ORANGE),
        ("sparse_gate090_alpha075", "Base + sparse residual", GREEN),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 3.15), gridspec_kw={"width_ratios": [1.3, 1]})
    for i, (key, label, color) in enumerate(methods):
        if key == "persistence":
            continue
        row = comp[key]
        point = row["relative_percent"]
        lo, hi = [100 * v / row["reference_local_iters"] for v in row["bootstrap"]["trajectory_ci95"]]
        a.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt="o", color=color,
                   capsize=3, markersize=5, lw=1.5)
        a.text(hi + .4, i, f"{row['delta_local_iters']:+,}", va="center", fontsize=7, color=color)
    a.axvline(0, color="black", lw=.8)
    a.set_yticks(range(len(methods)), [x[1] for x in methods])
    a.invert_yaxis()
    a.set_xlim(-13, 23)
    a.set_xlabel("Change in local iterations vs persistence (%)")
    a.set_title("A  Frozen held-out cohort, 21 paired completions")
    a.grid(axis="x", alpha=.2)

    direct = {x["reference"]: x for x in final["sparse_direct_contrasts"]}
    direct_names = [
        ("classical_beta050", "vs fixed β=.5"),
        ("classical_step004", "vs step-scaled base"),
        ("gru_cos099", "vs gated GRU"),
        ("gru_unconditional", "vs unconditional GRU"),
    ]
    for i, (key, label) in enumerate(direct_names):
        row = direct[key]
        point = row["delta_local_iters"]
        lo, hi = row["bootstrap"]["trajectory_ci95"]
        color = GREEN if hi < 0 else GREY
        b.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt="o", color=color,
                   capsize=3, markersize=5, lw=1.5)
    b.axvline(0, color="black", lw=.8, ls="--")
    b.set_yticks(range(4), [x[1] for x in direct_names])
    b.invert_yaxis()
    b.set_xlim(-28000, 4000)
    b.set_xticks([-25000, -15000, -5000, 0])
    b.set_xlabel("Sparse minus comparator iterations\n(negative favors sparse)")
    b.set_title("B  Direct trajectory contrasts")
    b.grid(axis="x", alpha=.2)
    save(fig, "fig2_final_local_iterations")


if __name__ == "__main__":
    main()
