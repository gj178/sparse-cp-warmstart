"""Verify the self-contained public release of the sparse-residual study."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = json.loads((ROOT / "PUBLIC_RELEASE_MANIFEST.json").read_text())
    bad = []
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.exists():
            bad.append((item["path"], "missing"))
        elif path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            bad.append((item["path"], "hash-or-size-mismatch"))
    assert not bad, bad[:10]
    assert manifest["version"] == "2.0.1"

    # v2 is a compact source/evidence release, not a redistribution of
    # commercial or proprietary solver artifacts. Small project-owned model
    # weights are allowed; vendor sources/binaries, databases and raw
    # polycrystal HDF5 files are not.
    manifest_paths = {item["path"] for item in manifest["files"]}
    forbidden_suffixes = (".dll", ".obj", ".exe", ".lib", ".odb")
    assert not any(p.lower().endswith(forbidden_suffixes) for p in manifest_paths)
    assert not any(
        p.lower().endswith(".h5") and "polycrystal" in p.lower()
        for p in manifest_paths
    )
    forbidden_names = ("oxford-umat.f", "cpsolver.f", "backstress.f", "crss.f")
    assert not any(
        any(name in p.lower() for name in forbidden_names) for p in manifest_paths
    )
    for rel in (
        "manuscript/warmstart_boundary_triptych_paper_en.md",
        "manuscript/warmstart_boundary_triptych_paper_en.docx",
        "manuscript/warmstart_boundary_triptych_paper_en.pdf",
        "manuscript/warmstart_boundary_triptych_supplementary_information.pdf",
        "src_polycrystal/w19_matched_silent_timing.py",
        "results/polycrystal_w19/tension_matched_timing_report.json",
        "results/polycrystal_closure/claim_ledger.json",
    ):
        assert (ROOT / rel).is_file(), rel

    w19 = json.loads(
        (
            ROOT / "results/polycrystal_w19/tension_matched_timing_report.json"
        ).read_text(encoding="utf-8")
    )
    assert w19["summary"]["fixed_counters"]["accepted_local_newton_work"] == 4184317
    assert w19["summary"]["on_cpu_s"] == [27.0, 26.0, 27.0, 26.0]
    assert w19["summary"]["off_cpu_s"] == [25.0] * 4
    assert w19["summary"]["all_on_runs_identify_w16_candidate"] is True
    assert w19["summary"]["all_on_runs_within_solution_tolerance"] is True

    triptych = (
        ROOT / "manuscript/warmstart_boundary_triptych_paper_en.md"
    ).read_text(encoding="utf-8")
    assert "4,184,317" in triptych
    assert "26.50 / 30.50" in triptych
    assert "25.00 / 29.25" in triptych
    assert "not a decomposition of pure neural-network cost" in triptych

    for rel in [
        "data/raw/train/training_dataset_v1.h5",
        "data/raw/validation/validation_dataset_v1.h5",
        "data/raw/calibration/calibration_dataset_v1.h5",
        "data/processed/online_v3/train/online_v3_sequences.h5",
        "data/processed/online_v3/validation/online_v3_sequences.h5",
    ]:
        with (ROOT / rel).open("rb") as stream:
            assert stream.read(8) == b"\x89HDF\r\n\x1a\n", rel

    summary = json.loads(
        (ROOT / "results/sparse_residual_2026/summary.json").read_text()
    )
    final = summary["final"]
    assert final["common_paired_trajectories"] == 21
    totals = {
        x["method"]: x["intervention_local_iters"]
        for x in final["comparisons_vs_persistence"]
    }
    assert totals["persistence"] == 159791
    assert totals["classical_step004"] == 152197
    assert totals["gru_cos099"] == 156746
    assert totals["sparse_gate090_alpha075"] == 151713
    direct = {x["reference"]: x for x in final["sparse_direct_contrasts"]}
    assert direct["classical_step004"]["delta_local_iters"] == -484
    assert direct["gru_cos099"]["delta_local_iters"] == -5033
    activation = final["sparse_vs_step_state_activation"]
    assert (activation["states"], activation["activated"]) == (16128, 160)
    assert summary["model"]["train_events"] == 28334
    assert summary["model"]["validation_events"] == 6945

    with (ROOT / "manuscript/sparse_residual_paper_claim_map.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        claims = list(csv.DictReader(stream))
    assert len(claims) == 27
    standalone = (
        ROOT / "manuscript/sparse_residual_paper_en.md"
    ).read_text(encoding="utf-8")
    integrated = (
        ROOT / "manuscript/integrated_warmstart_paper_en.md"
    ).read_text(encoding="utf-8")
    assert "+\\mathbf 1(c_t\\le0.90)" in standalone
    assert "+\\mathbf 1(c_t\\le0.90)" in integrated
    assert "most of its aggregate difference already exists" in integrated
    print(json.dumps({
        "status": "public release verified",
        "manifest_files": len(manifest["files"]),
        "paper_claims": len(claims),
        "final_pairs": final["common_paired_trajectories"],
    }, indent=2))


if __name__ == "__main__":
    main()
