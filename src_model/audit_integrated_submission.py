"""Mechanical checks for the integrated journal-facing manuscript package."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    paper = ROOT / "manuscript/integrated_warmstart_paper_en.md"
    text = paper.read_text(encoding="utf-8")
    abstract = text.split("## Abstract\n\n", 1)[1].split("\n\n**Keywords", 1)[0]
    abstract_words = len(abstract.split())
    assert abstract_words <= 250
    keywords = re.search(r"\*\*Keywords:\*\* (.*)", text).group(1).split("; ")
    assert 1 <= len(keywords) <= 7

    highlights = (
        ROOT / "manuscript/integrated_warmstart_highlights.txt"
    ).read_text(encoding="utf-8").splitlines()
    assert 3 <= len(highlights) <= 5
    assert max(map(len, highlights)) <= 85
    assert highlights[1] == (
        "Classical base gives 7,594 of 8,078 iterations saved by sparse method vs persistence."
    )

    assert len(re.findall(r"^\*Table \d+\.", text, flags=re.M)) == 8
    image_paths = re.findall(r"^!\[[^\]]*\]\(([^)]+)\)", text, flags=re.M)
    assert len(image_paths) == 6
    assert all((paper.parent / rel).exists() for rel in image_paths)
    assert text.count("\\[") == text.count("\\]")
    assert text.count("$") % 2 == 0

    derived = json.loads(
        (ROOT / "results/integrated_warmstart_synthesis.json").read_text()
    )
    first = derived["attribution"]["sparse_vs_persistence"]
    assert (first["total_saving"], first["classical_base_saving"], first["residual_increment"]) == (
        8078,
        7594,
        484,
    )
    second = derived["attribution"]["sparse_vs_gated_recurrence"]
    assert (second["total_gap"], second["classical_base_stage"], second["residual_stage"]) == (
        5033,
        4549,
        484,
    )
    dev = derived["gate_calibration"]["development"]
    final = derived["gate_calibration"]["final"]
    assert (dev["paired_trajectories"], dev["calls"], dev["favourable"], dev["harmful"], dev["unchanged"]) == (
        20,
        172,
        168,
        3,
        1,
    )
    assert (final["paired_trajectories"], final["calls"], final["favourable"], final["harmful"], final["unchanged"]) == (
        21,
        160,
        128,
        20,
        12,
    )

    for rel in [
        "manuscript/integrated_figures/fig6_attribution_and_gate_calibration.png",
        "manuscript/graphical_abstract_warmstart.png",
    ]:
        with (ROOT / rel).open("rb") as stream:
            width, _ = Image.open(stream).size
        assert width >= 1328

    render_source = (
        ROOT / "src_model/render_integrated_summary_figure.py"
    ).read_text(encoding="utf-8")
    for required_label in (
        "Second internally\\nfrozen cohort",
        "of 8,078 saved vs persistence",
        "7,594 classical + 484 residual",
    ):
        assert required_label in render_source

    # The editable manuscript embeds Figure 6; keep it byte-identical to the
    # source PNG so a regenerated label cannot remain stale in the Word file.
    fig6 = ROOT / "manuscript/integrated_figures/fig6_attribution_and_gate_calibration.png"
    with zipfile.ZipFile(ROOT / "manuscript/JCS_manuscript_editable.docx") as archive:
        embedded = archive.read("word/media/image6.png")
    assert hashlib.sha256(embedded).digest() == hashlib.sha256(fig6.read_bytes()).digest()

    print(
        json.dumps(
            {
                "status": "integrated submission package verified",
                "abstract_words": abstract_words,
                "keywords": len(keywords),
                "highlights": len(highlights),
                "max_highlight_chars": max(map(len, highlights)),
                "tables": 8,
                "figures": len(image_paths),
                "graphical_abstract_min_width_px": 1328,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
