"""Render the data-derived attribution and gate-calibration summary figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript/integrated_figures"

BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
RED = "#E45756"
GRAY = "#BAB0AC"
INK = "#252525"


def derive_counts() -> dict:
    summary = json.loads(
        (ROOT / "results/sparse_residual_2026/summary.json").read_text()
    )
    boundary = json.loads(
        (ROOT / "results/boundary_method_2026/confirmatory_summary.json").read_text()
    )
    final = summary["final"]
    totals = {
        row["method"]: row["intervention_local_iters"]
        for row in final["comparisons_vs_persistence"]
    }

    dev_rows = summary["development"]["paired_trajectories"]
    dev_base = summary["development"]["base_selection_local_iters"][
        "classic_step_size004"
    ]
    dev_sparse = summary["development"]["utility_gate_local_iters"][
        "gate090_alpha075"
    ]

    excluded = set(boundary["baseline"]["incomplete_ids"])
    sparse_dir = (
        ROOT / "results/sparse_residual_2026/dev_utility_gate_v1/gate090_alpha075"
    )
    base_dir = ROOT / "results/sparse_residual_2026/dev_step_v1/classic_step_size004"
    calls = favourable = harmful = unchanged = 0
    used_pairs = 0
    for sparse_path in sorted(sparse_dir.glob("FV1_*.csv")):
        pid = sparse_path.stem
        if pid in excluded:
            continue
        used_pairs += 1
        sparse = pd.read_csv(sparse_path).sort_values(["kinc", "npt"])
        base = pd.read_csv(base_dir / sparse_path.name).sort_values(["kinc", "npt"])
        if not sparse[["kinc", "npt"]].equals(base[["kinc", "npt"]]):
            raise RuntimeError(f"Development accepted states differ for {pid}")
        active = sparse["used"].to_numpy() == 1
        delta = sparse["local_iters"].to_numpy() - base["local_iters"].to_numpy()
        calls += int(active.sum())
        favourable += int(((delta < 0) & active).sum())
        harmful += int(((delta > 0) & active).sum())
        unchanged += int(((delta == 0) & active).sum())

    activation = final["sparse_vs_step_state_activation"]
    result = {
        "notes": {
            "attribution": "Arithmetic telescoping of paired point estimates; not a causal variance decomposition.",
            "calibration": "Development results are selection-optimistic; final results use new orientations.",
            "trajectory_change": "Trajectory-level iteration changes include downstream Newton effects.",
        },
        "final_local_iterations": totals,
        "attribution": {
            "sparse_vs_persistence": {
                "total_saving": totals["persistence"]
                - totals["sparse_gate090_alpha075"],
                "classical_base_saving": totals["persistence"]
                - totals["classical_step004"],
                "residual_increment": totals["classical_step004"]
                - totals["sparse_gate090_alpha075"],
                "residual_delta_bootstrap95": next(
                    row["bootstrap"]["trajectory_ci95"]
                    for row in final["sparse_direct_contrasts"]
                    if row["reference"] == "classical_step004"
                ),
            },
            "sparse_vs_gated_recurrence": {
                "total_gap": totals["gru_cos099"]
                - totals["sparse_gate090_alpha075"],
                "classical_base_stage": totals["gru_cos099"]
                - totals["classical_step004"],
                "residual_stage": totals["classical_step004"]
                - totals["sparse_gate090_alpha075"],
            },
        },
        "gate_calibration": {
            "development": {
                "paired_trajectories": used_pairs,
                "base_local_iters": dev_base,
                "gate_local_iters": dev_sparse,
                "trajectory_change": dev_sparse - dev_base,
                "calls": calls,
                "favourable": favourable,
                "harmful": harmful,
                "unchanged": unchanged,
            },
            "final": {
                "paired_trajectories": final["common_paired_trajectories"],
                "base_local_iters": totals["classical_step004"],
                "gate_local_iters": totals["sparse_gate090_alpha075"],
                "trajectory_change": totals["sparse_gate090_alpha075"]
                - totals["classical_step004"],
                "calls": activation["activated"],
                "favourable": activation["beneficial"],
                "harmful": activation["harmful"],
                "unchanged": activation["equal"],
            },
        },
    }

    expected = {
        "dev_pairs": (used_pairs, dev_rows),
        "dev_calls": (calls, 172),
        "dev_outcomes": ((favourable, harmful, unchanged), (168, 3, 1)),
        "dev_change": (result["gate_calibration"]["development"]["trajectory_change"], -1522),
        "final_outcomes": (
            (activation["beneficial"], activation["harmful"], activation["equal"]),
            (128, 20, 12),
        ),
        "final_change": (result["gate_calibration"]["final"]["trajectory_change"], -484),
    }
    for name, (observed, wanted) in expected.items():
        if observed != wanted:
            raise RuntimeError(f"{name}: observed {observed}, expected {wanted}")
    return result


def add_panel_label(ax, label: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    ax.text(
        -0.13,
        1.17,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=INK,
    )


def render(data: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#777777",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": "#555555",
            "ytick.color": INK,
            "svg.fonttype": "none",
        }
    )
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.45),
        gridspec_kw={"width_ratios": [1.08, 1.0]},
    )
    fig.patch.set_facecolor("white")

    # Panel A: arithmetic attribution of paired point-estimate differences.
    rows = [
        (
            "vs persistence\n−8,078 iterations",
            data["attribution"]["sparse_vs_persistence"]["classical_base_saving"],
            data["attribution"]["sparse_vs_persistence"]["residual_increment"],
        ),
        (
            "vs gated GRU\n−5,033 iterations",
            data["attribution"]["sparse_vs_gated_recurrence"]["classical_base_stage"],
            data["attribution"]["sparse_vs_gated_recurrence"]["residual_stage"],
        ),
    ]
    y_positions = [1, 0]
    for y, (_, base_part, residual_part) in zip(y_positions, rows):
        total = base_part + residual_part
        base_share = 100 * base_part / total
        residual_share = 100 * residual_part / total
        ax1.barh(
            y,
            base_share,
            height=0.46,
            color=BLUE,
            edgecolor="white",
            linewidth=1.2,
            label="Classical-base stage",
        )
        ax1.barh(
            y,
            residual_share,
            left=base_share,
            height=0.46,
            color=ORANGE,
            edgecolor="white",
            linewidth=1.2,
            label="Residual stage",
        )
        ax1.text(
            base_share / 2,
            y,
            f"{base_part:,}  ({base_share:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontsize=9.3,
            fontweight="bold",
        )
        ax1.annotate(
            f"{residual_part:,}  ({residual_share:.1f}%)\n95% CI crosses zero",
            xy=(base_share + residual_share / 2, y + 0.12),
            xytext=(61, y + 0.42),
            ha="left",
            va="bottom",
            fontsize=8.6,
            color="#9A4D00",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#9A4D00", "lw": 0.9},
        )

    ax1.set_yticks(y_positions, [row[0] for row in rows])
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.56, 1.88)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax1.set_xlabel("Share of the paired point-estimate difference")
    ax1.grid(axis="x", color="#DDDDDD", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=8)
    add_panel_label(ax1, "a", "Attribution of local-iteration savings")
    handles, labels = ax1.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax1.legend(
        list(unique.values()),
        list(unique.keys()),
        loc="lower left",
        bbox_to_anchor=(-0.01, -0.34),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1.2,
        columnspacing=1.2,
    )
    ax1.text(
        0,
        -0.49,
        "Arithmetic attribution, not a causal variance decomposition.",
        transform=ax1.transAxes,
        fontsize=7.7,
        color="#666666",
    )

    # Panel B: gate outcome mix in development and the second internally frozen cohort.
    dev = data["gate_calibration"]["development"]
    final = data["gate_calibration"]["final"]
    outcome_rows = [
        (
            f"Development\n{dev['paired_trajectories']} trajectories · {dev['calls']} calls\n"
            f"net {dev['trajectory_change']:,} iterations",
            dev,
        ),
        (
            f"Second internally\nfrozen cohort\n{final['paired_trajectories']} trajectories · {final['calls']} calls\n"
            f"net {final['trajectory_change']:,} iterations",
            final,
        ),
    ]
    for y, (_, row) in zip(y_positions, outcome_rows):
        total = row["calls"]
        parts = [
            (row["favourable"], GREEN, "Favourable"),
            (row["harmful"], RED, "Harmful"),
            (row["unchanged"], GRAY, "Unchanged"),
        ]
        left = 0.0
        for count, color, label in parts:
            share = 100 * count / total
            ax2.barh(
                y,
                share,
                left=left,
                height=0.46,
                color=color,
                edgecolor="white",
                linewidth=1.2,
                label=label,
            )
            if label == "Favourable":
                text_color = "white" if color != GRAY else INK
                ax2.text(
                    left + share / 2,
                    y,
                    f"{share:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=text_color,
                )
            left += share

    # Direct labels for the narrow final-cohort harmful and null segments.
    final_harm_center = 100 * (
        final["favourable"] + final["harmful"] / 2
    ) / final["calls"]
    ax2.annotate(
        f"{final['harmful']} harmful ({100 * final['harmful'] / final['calls']:.1f}%)",
        xy=(final_harm_center, 0.10),
        xytext=(48, -0.43),
        ha="left",
        fontsize=8.4,
        color="#9B2D2F",
        arrowprops={"arrowstyle": "-", "color": "#9B2D2F", "lw": 0.9},
    )
    dev_harm_center = 100 * (
        dev["favourable"] + dev["harmful"] / 2
    ) / dev["calls"]
    ax2.annotate(
        f"{dev['harmful']} harmful ({100 * dev['harmful'] / dev['calls']:.1f}%)",
        xy=(dev_harm_center, 1.10),
        xytext=(46, 1.48),
        ha="left",
        fontsize=8.4,
        color="#9B2D2F",
        arrowprops={"arrowstyle": "-", "color": "#9B2D2F", "lw": 0.9},
    )
    ax2.set_yticks(y_positions, [row[0] for row in outcome_rows])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.58, 1.62)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.set_xlabel("Share of neural-network calls")
    ax2.grid(axis="x", color="#DDDDDD", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.tick_params(axis="y", length=0, pad=8)
    add_panel_label(ax2, "b", "Gate calibration drift")
    handles, labels = ax2.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax2.legend(
        list(unique.values()),
        list(unique.keys()),
        loc="lower left",
        bbox_to_anchor=(-0.01, -0.34),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        handlelength=1.2,
        columnspacing=1.0,
    )

    fig.subplots_adjust(left=0.14, right=0.985, top=0.82, bottom=0.25, wspace=0.42)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig6_attribution_and_gate_calibration.png", dpi=300)
    fig.savefig(OUT / "fig6_attribution_and_gate_calibration.pdf")
    plt.close(fig)


def main() -> None:
    data = derive_counts()
    target = ROOT / "results/integrated_warmstart_synthesis.json"
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    render(data)
    render_graphical_abstract()
    print(
        json.dumps(
            {
                "status": "integrated summary figure rendered",
                "source_data": str(target),
                "figure_dir": str(OUT),
            },
            indent=2,
        )
    )


def render_graphical_abstract() -> None:
    """Render a 13 cm-wide graphical abstract readable at final display size."""
    fig = plt.figure(figsize=(13 / 2.54, 5.25 / 2.54), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.945,
        "Stress accuracy is not solver utility",
        ha="center",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
    )

    cards = [
        {
            "x": 0.018,
            "edge": "#D97706",
            "face": "#FFF4E5",
            "header": "More accurate GRU",
            "big": "+5.37%",
            "big_color": "#B84F00",
            "line1": "local Newton iterations",
            "line2": "24 trajectories · 5 seeds",
        },
        {
            "x": 0.344,
            "edge": BLUE,
            "face": "#EDF4FA",
            "header": "Local saving attribution",
            "big": "94%",
            "big_color": "#285D8F",
            "line1": "of 8,078 saved vs persistence",
            "line2": "7,594 classical + 484 residual",
        },
        {
            "x": 0.670,
            "edge": GREEN,
            "face": "#EEF7ED",
            "header": "Event-driven residual",
            "big": "0.992%",
            "big_color": "#2F7735",
            "line1": "of states execute the network",
            "line2": "no resolved wall-time gain",
        },
    ]
    card_w, card_h, card_y = 0.312, 0.66, 0.19
    for card in cards:
        x = card["x"]
        ax.add_patch(
            FancyBboxPatch(
                (x, card_y),
                card_w,
                card_h,
                boxstyle="round,pad=0.008,rounding_size=0.025",
                linewidth=1.1,
                edgecolor=card["edge"],
                facecolor=card["face"],
            )
        )
        cx = x + card_w / 2
        ax.text(
            cx,
            card_y + card_h - 0.075,
            card["header"],
            ha="center",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            cx,
            card_y + 0.375,
            card["big"],
            ha="center",
            va="center",
            fontsize=18.5,
            fontweight="bold",
            color=card["big_color"],
        )
        ax.text(
            cx,
            card_y + 0.188,
            card["line1"],
            ha="center",
            va="center",
            fontsize=7.0,
            color=INK,
        )
        ax.text(
            cx,
            card_y + 0.085,
            card["line2"],
            ha="center",
            va="center",
            fontsize=6.35,
            color="#4D4D4D",
        )

    ax.text(
        0.5,
        0.075,
        "Test against strong classical baselines  •  measure local work and complete solve cost",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color="#444444",
    )
    fig.savefig(ROOT / "manuscript/graphical_abstract_warmstart.png", dpi=300)
    fig.savefig(ROOT / "manuscript/graphical_abstract_warmstart.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
