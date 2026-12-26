"""Mechanical consistency checks for the sparse-residual follow-up."""
from __future__ import annotations

import hashlib
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads(
        (ROOT / "results/sparse_residual_2026/summary.json").read_text()
    )
    final = summary["final"]
    assert final["trajectories"] == 24
    assert final["common_paired_trajectories"] == 21
    expected = {
        "persistence": 159791,
        "classical_beta050": 152664,
        "classical_step004": 152197,
        "gru_unconditional": 173514,
        "gru_cos099": 156746,
        "sparse_gate090_alpha075": 151713,
    }
    comparisons = {x["method"]: x for x in final["comparisons_vs_persistence"]}
    assert {k: comparisons[k]["intervention_local_iters"] for k in expected} == expected
    direct = {x["reference"]: x for x in final["sparse_direct_contrasts"]}
    assert direct["classical_step004"]["delta_local_iters"] == -484
    assert direct["classical_step004"]["bootstrap"]["trajectory_ci95"] == [-1419.025, 342.0]
    assert direct["gru_cos099"]["delta_local_iters"] == -5033
    assert direct["gru_unconditional"]["delta_local_iters"] == -21801
    activation = final["sparse_vs_step_state_activation"]
    assert activation["states"] == 16128
    assert activation["activated"] == 160
    assert (activation["beneficial"], activation["harmful"], activation["equal"]) == (128, 20, 12)
    assert summary["profile"]["all_iterations_match_main"]
    assert summary["profile"]["runs"] == 21
    timing = summary["timing"]
    assert timing["pairs"] == 21
    assert timing["wall_percent"]["bootstrap95_mean"][0] < 0 < timing["wall_percent"]["bootstrap95_mean"][1]
    assert timing["abaqus_cpu_percent"]["bootstrap95_mean"][0] < 0 < timing["abaqus_cpu_percent"]["bootstrap95_mean"][1]
    metrics = summary["model"]
    assert metrics["train_events"] == 28334 and metrics["validation_events"] == 6945
    assert abs(metrics["component_rmse_reduction_percent"] - 56.93177) < 1e-3
    paper = (ROOT / "manuscript/sparse_residual_paper_en.md").read_text(encoding="utf-8")
    for token in [
        "159,791", "152,197", "173,514", "156,746", "151,713",
        "−0.318%", "−1,419 to +342", "5,033", "160 of 16,128",
    ]:
        assert token in paper, token
    with (ROOT / "manuscript/sparse_residual_paper_claim_map.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        claims = list(csv.DictReader(stream))
    assert len(claims) == 27
    manifest = json.loads(
        (ROOT / "results/sparse_residual_2026/reproducibility_manifest.json").read_text()
    )
    assert all("missing" not in x for x in manifest["files"])
    for entry in manifest["files"][:30]:
        path = ROOT / entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    print(json.dumps({
        "status": "sparse-residual mechanical checks passed",
        "final_pairs": final["common_paired_trajectories"],
        "activated": activation["activated"],
        "timing_pairs": timing["pairs"],
        "profile_runs": summary["profile"]["runs"],
        "manifest_files": len(manifest["files"]),
        "paper_claims": len(claims),
    }, indent=2))


if __name__ == "__main__":
    main()
