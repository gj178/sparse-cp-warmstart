"""Mechanical and evidence-bound checks for the three-stage manuscript."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript/warmstart_boundary_triptych_paper_en.md"
HIGHLIGHTS = ROOT / "manuscript/warmstart_boundary_triptych_highlights.txt"
CLAIM_MAP = ROOT / "manuscript/warmstart_boundary_triptych_claim_map.csv"


def main() -> None:
    text = PAPER.read_text(encoding="utf-8")
    abstract = text.split("## Abstract\n\n", 1)[1].split("\n\n**Keywords", 1)[0]
    abstract_words = len(abstract.split())
    assert abstract_words <= 250

    keywords = re.search(r"\*\*Keywords:\*\* (.*)", text).group(1).split("; ")
    assert 1 <= len(keywords) <= 7

    highlights = HIGHLIGHTS.read_text(encoding="utf-8").splitlines()
    assert len(highlights) == 5
    assert max(map(len, highlights)) <= 85
    assert any("9.95%" in line for line in highlights)
    assert any("1.50 s CPU" in line for line in highlights)

    table_numbers = [
        int(x) for x in re.findall(r"^\*Table (\d+)\.", text, flags=re.M)
    ]
    assert table_numbers == list(range(1, 11)), table_numbers
    figure_numbers = [
        int(x) for x in re.findall(r"^\*Figure (\d+)\.", text, flags=re.M)
    ]
    assert figure_numbers == list(range(1, 11)), figure_numbers

    image_paths = re.findall(r"^!\[[^\]]*\]\(([^)]+)\)", text, flags=re.M)
    assert len(image_paths) == 10
    assert len(set(image_paths)) == 10
    for relative in image_paths:
        image = (PAPER.parent / relative).resolve()
        assert image.is_file(), relative
        with image.open("rb") as stream:
            width, height = Image.open(stream).size
        assert width >= 1000 and height >= 500, (relative, width, height)

    graphical_abstract = ROOT / "manuscript/graphical_abstract_triptych.png"
    assert graphical_abstract.is_file()
    with graphical_abstract.open("rb") as stream:
        graphical_width, graphical_height = Image.open(stream).size
    assert graphical_width >= 1328 and graphical_height >= 500

    assert text.count("\\[") == text.count("\\]")
    assert text.count("$") % 2 == 0
    supplement = (
        ROOT / "manuscript/warmstart_boundary_triptych_supplementary_information.md"
    ).read_text(encoding="utf-8")
    for required in (
        "Supplementary Table S1. Classical warm-start development",
        "Supplementary Table S2. Residual development relative to the selected base",
        "147,004",
        "145,482",
    ):
        assert required in supplement, required
    assert "Table 4. Classical warm-start development" not in text
    assert "Table 5. Residual development" not in text
    assert "Supplementary Table S1" in text and "Supplementary Table S2" in text
    for heading in (
        "## 5. Stage III: a three-dimensional polycrystal RVE",
        "### 6.9 Path specialization recovers accuracy that unified students lose",
        "### 6.10 Real calibration Newton work improves without a global iteration change",
        "### 6.11 Matched silent timing separates local utility from complete implementation cost",
        "## 7. Discussion",
        "## 8. Conclusions",
    ):
        assert heading in text, heading

    # Bind headline polycrystal numbers back to machine-readable evidence.
    w16 = json.loads(
        (ROOT / "results/polycrystal_w16/routed_experts_newton_report.json").read_text(
            encoding="utf-8"
        )
    )
    rows = {row["path"]: row for row in w16["rows"]}
    assert [rows[p]["hybrid"]["local_work"] for p in ("tension", "compression", "shear", "nonprop")] == [
        4184317,
        4191290,
        3511099,
        10146098,
    ]
    assert all(rows[p]["off"]["global_iters"] == rows[p]["record"]["global_iters"] == rows[p]["hybrid"]["global_iters"] for p in rows)
    w19 = json.loads(
        (ROOT / "results/polycrystal_w19/tension_matched_timing_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert w19["summary"]["fixed_counters"]["accepted_local_newton_work"] == 4184317
    assert w19["summary"]["on_cpu_s"] == [27.0, 26.0, 27.0, 26.0]
    assert w19["summary"]["off_cpu_s"] == [25.0] * 4
    assert w19["summary"]["on_wall_s"] == [31.0, 30.0, 31.0, 30.0]
    assert w19["summary"]["off_wall_s"] == [30.0, 29.0, 29.0, 29.0]
    assert abs(w19["summary"]["mean_paired_cpu_difference_s"] - 1.5) < 1e-12
    assert abs(w19["summary"]["mean_paired_wall_difference_s"] - 1.25) < 1e-12
    for required in (
        "4,184,317",
        "26.50 / 30.50",
        "25.00 / 29.25",
        "+1.50 / +1.25",
        "9.95%",
        "7.10%",
        "0.87%",
    ):
        assert required in text, required

    # Every evidence source in the human-readable claim map must resolve.
    with CLAIM_MAP.open(encoding="utf-8", newline="") as handle:
        claims = list(csv.DictReader(handle))
    assert len(claims) == 11
    for row in claims:
        for relative in row["evidence"].split("; "):
            assert (ROOT / relative).is_file(), (row["claim_id"], relative)

    # If the Word package exists, every manuscript PNG must be embedded
    # byte-for-byte so prose updates cannot leave stale graphics behind.
    docx = ROOT / "manuscript/warmstart_boundary_triptych_paper_en.docx"
    embedded_ok = None
    if docx.is_file():
        expected = {
            hashlib.sha256(((PAPER.parent / relative).resolve()).read_bytes()).hexdigest()
            for relative in image_paths
        }
        with zipfile.ZipFile(docx) as archive:
            embedded = {
                hashlib.sha256(archive.read(name)).hexdigest()
                for name in archive.namelist()
                if name.startswith("word/media/")
            }
        assert expected <= embedded, (len(expected), len(embedded))
        embedded_ok = True

    print(
        json.dumps(
            {
                "status": "three-stage author-review manuscript verified",
                "abstract_words": abstract_words,
                "keywords": len(keywords),
                "highlights": len(highlights),
                "max_highlight_chars": max(map(len, highlights)),
                "tables": len(table_numbers),
                "supplementary_tables": 2,
                "figures": len(image_paths),
                "graphical_abstract_px": [graphical_width, graphical_height],
                "claim_map_rows": len(claims),
                "docx_embedded_figures_verified": embedded_ok,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
