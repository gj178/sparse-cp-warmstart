"""Mechanical evidence checks for the boundary/methodology manuscript draft."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads(
        (ROOT / "results/boundary_method_2026/confirmatory_summary.json").read_text()
    )
    timing = json.loads(
        (ROOT / "results/boundary_method_2026/timing_classical_FV1_0861_summary.json").read_text()
    )
    paper = (ROOT / "manuscript/boundary_method_paper_en.md").read_text(encoding="utf-8")
    assert "{{" not in paper and "TBD" not in paper
    assert summary["baseline"]["solver_completed"] == 20
    assert summary["baseline"]["local_iters"] == 154772
    expected = {
        "classical_beta100": (-641, 154131),
        "classical_beta050": (-5360, 149412),
        "neural_seed20261224": (-3470, 151302),
        "neural_seed20261225": (-2876, 151896),
        "neural_seed20261226": (-4204, 150568),
        "neural_seed20261227": (-3623, 151149),
        "neural_seed20261228": (-4053, 150719),
    }
    for method, (delta, total) in expected.items():
        a = summary["methods"][method]
        assert a["delta_iters"] == delta and a["intervention_local_iters"] == total
        assert a["solver_completed"] == a["paired_complete_trajectories"] == 20
        if method != "classical_beta100":
            assert a["bootstrap"]["trajectory_ci95"][1] < 0
        else:
            assert a["bootstrap"]["trajectory_ci95"][0] < 0 < a["bootstrap"]["trajectory_ci95"][1]
    ns = summary["neural_across_seed"]
    assert abs(ns["mean_delta_iters"] - (-3645.2)) < 1e-9
    assert ns["seeds_with_negative_total"] == 5
    for row in summary["neural_vs_best_classical_descriptive"]:
        assert row["neural_minus_classical_local_iters"] > 0
        assert row["trajectories_neural_better"] == 5
        assert row["trajectories_neural_worse"] == 15
        assert row["analysis_role"].startswith("secondary descriptive contrast")
        trajectory_ci = row["descriptive_bootstrap"]["trajectory_ci95"]
        cluster_ci = row["descriptive_bootstrap"]["orientation_cluster_ci95"]
        assert trajectory_ci[0] < 0 < trajectory_ci[1]
        assert cluster_ci[0] < 0 < cluster_ci[1]
    assert timing["local_saved"] == 1090
    assert timing["all_jobs_successful"] and timing["n_per_mode"] == 8
    wall = timing["metrics"]["process_wall_s"]
    os_cpu = timing["metrics"]["standard_os_cpu_s"]
    abq = timing["metrics"]["abaqus_cpu_reported_s"]
    assert abs(wall["difference_percent"] - 0.3298505474254031) < 1e-12
    assert abs(os_cpu["difference_percent"] - (-2.127659574468085)) < 1e-12
    assert abs(abq["difference_percent"] - (-2.857142857142857)) < 1e-12
    for token in ["154,772", "−5,360", "−3.463%", "−3,470", "−4,204",
                  "+1,156", "+2,484", "internal outcome-blind protocol freeze",
                  "not statistical superiority", "14.521±0.121",
                  "−2.128%", "−2.857%"]:
        assert token in paper, token
    with (ROOT / "manuscript/boundary_paper_claim_map.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        claims = list(csv.DictReader(stream))
    assert len(claims) == 26
    assert all(len(row) == 4 and row["claim_id"].startswith("C") for row in claims)
    figures = sorted((ROOT / "manuscript/boundary_figures").glob("fig*"))
    assert len(figures) == 6 and all(p.stat().st_size > 10000 for p in figures)
    manifest = json.loads(
        (ROOT / "results/corrected_symmetry_v2/reproducibility_manifest.json").read_text()
    )
    assert manifest["files"] and all("missing" not in entry for entry in manifest["files"])
    print(json.dumps({
        "status": "mechanical evidence checks passed",
        "claims": len(claims),
        "figures": len(figures),
        "manifest_files": len(manifest["files"]),
    }, indent=2))


if __name__ == "__main__":
    main()
