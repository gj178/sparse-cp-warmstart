"""Render a graphical abstract spanning the three evidence stages."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript"
INK = "#252525"


def main() -> None:
    fig = plt.figure(figsize=(13 / 2.54, 5.7 / 2.54), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Accuracy is not solver utility across scales",
        ha="center",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
    )
    cards = [
        {
            "x": 0.016,
            "edge": "#D97706",
            "face": "#FFF4E5",
            "header": "Stage I  Recurrent",
            "big": "+5.37%",
            "color": "#B84F00",
            "line1": "local Newton iterations",
            "line2": "classical extrapolator saves 3.46%",
        },
        {
            "x": 0.341,
            "edge": "#2F6FA2",
            "face": "#EDF4FA",
            "header": "Stage II  Event-driven",
            "big": "0.992%",
            "color": "#285D8F",
            "line1": "of states execute the network",
            "line2": "learned gain vs strong base unresolved",
            "line2_size": 5.2,
        },
        {
            "x": 0.666,
            "edge": "#2F7735",
            "face": "#EEF7ED",
            "header": "Stage III  Polycrystal",
            "big": "−9.95%",
            "color": "#2F7735",
            "line1": "inner Newton work, calibration RVE",
            "line2": "matched silent CPU still +1.50 s",
            "line1_size": 6.15,
        },
    ]
    card_w, card_h, card_y = 0.318, 0.665, 0.18
    for card in cards:
        x = card["x"]
        ax.add_patch(
            FancyBboxPatch(
                (x, card_y),
                card_w,
                card_h,
                boxstyle="round,pad=0.007,rounding_size=0.023",
                linewidth=1.05,
                edgecolor=card["edge"],
                facecolor=card["face"],
            )
        )
        center = x + card_w / 2
        ax.text(
            center,
            card_y + card_h - 0.072,
            card["header"],
            ha="center",
            va="top",
            fontsize=7.15,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            center,
            card_y + 0.37,
            card["big"],
            ha="center",
            va="center",
            fontsize=17.5,
            fontweight="bold",
            color=card["color"],
        )
        ax.text(
            center,
            card_y + 0.18,
            card["line1"],
            ha="center",
            va="center",
            fontsize=card.get("line1_size", 6.55),
            color=INK,
        )
        ax.text(
            center,
            card_y + 0.082,
            card["line2"],
            ha="center",
            va="center",
            fontsize=card.get("line2_size", 5.9),
            color="#4D4D4D",
        )
    ax.text(
        0.5,
        0.065,
        "Measure local Newton work  •  global convergence  •  complete implementation cost",
        ha="center",
        va="center",
        fontsize=6.45,
        fontweight="bold",
        color="#444444",
    )
    fig.savefig(OUT / "graphical_abstract_triptych.png", dpi=300)
    fig.savefig(OUT / "graphical_abstract_triptych.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
