"""Invariants for the W2 M03 candidate matrix and S03 Fortran smoke."""

from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from src_polycrystal.candidate_matrix import generate_repaired_morphology
from src_polycrystal.rve import periodic_face_components

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "polycrystal_w2"


class CandidateRepairTests(unittest.TestCase):
    def test_repair_is_deterministic_and_guarantees_one_component(self) -> None:
        first = generate_repaired_morphology(100, 12, 20261227)
        second = generate_repaired_morphology(100, 12, 20261227)
        np.testing.assert_array_equal(first.morphology.sites, second.morphology.sites)
        np.testing.assert_array_equal(first.morphology.labels, second.morphology.labels)
        np.testing.assert_array_equal(first.raw_labels, second.raw_labels)
        counts = np.bincount(first.morphology.labels.ravel(), minlength=100)
        self.assertEqual(len(counts), 100)
        self.assertEqual(int(counts.sum()), 1728)
        self.assertEqual((int(counts.min()), int(counts.max())), (4, 47))
        self.assertEqual(first.raw_extra_components, 7)
        self.assertEqual(first.relocation_events, 7)
        self.assertEqual(first.unique_voxels_changed, 7)
        for grain in range(100):
            self.assertEqual(len(periodic_face_components(first.morphology.labels, grain)), 1, grain + 1)

    def test_mesh_levels_reuse_the_same_sites(self) -> None:
        coarse = generate_repaired_morphology(60, 12, 20261227)
        fine = generate_repaired_morphology(60, 24, 20261227)
        np.testing.assert_array_equal(coarse.morphology.sites, fine.morphology.sites)
        self.assertFalse(np.array_equal(coarse.morphology.labels, fine.morphology.labels))
        # The returned raw grid is retained separately from the repaired map.
        self.assertFalse(np.array_equal(coarse.raw_labels, coarse.morphology.labels))
        sites30 = generate_repaired_morphology(30, 12, 20261227).morphology.sites
        sites100 = generate_repaired_morphology(100, 12, 20261227).morphology.sites
        np.testing.assert_array_equal(sites30, coarse.morphology.sites[:30])
        np.testing.assert_array_equal(coarse.morphology.sites, sites100[:60])


class CandidateArtifactTests(unittest.TestCase):
    def test_matrix_has_nine_rows_and_expected_scaling_counts(self) -> None:
        with (RESULTS / "m03_candidate_matrix.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 9)
        self.assertEqual({int(row["grain_count"]) for row in rows}, {30, 60, 100})
        expected_mesh = {
            "12": (1728, 2197, 6591, 13824),
            "18": (5832, 6859, 20577, 46656),
            "24": (13824, 15625, 46875, 110592),
        }
        for row in rows:
            elements, nodes, dofs, ips = expected_mesh[row["resolution"]]
            self.assertEqual(int(row["elements"]), elements)
            self.assertEqual(int(row["nodes"]), nodes)
            self.assertEqual(int(row["displacement_dofs_assumed_all_free"]), dofs)
            self.assertEqual(int(row["integration_points_full_c3d8"]), ips)
            self.assertAlmostEqual(float(row["estimated_cpu_s"]), elements * 0.024, places=6)
            self.assertAlmostEqual(float(row["estimated_wall_s"]), elements * 0.026, places=6)
            self.assertEqual(row["legacy_ce1000_ci8_predictor_fits"], "False")
            self.assertEqual(int(row["planned_legacy_dense_gru_payload_bytes_est"]), 152760 + 1108 * ips)

    def test_candidate_voxel_statistics_sum_to_elements(self) -> None:
        with (RESULTS / "m03_grain_voxel_statistics.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), (30 + 60 + 100) * 3)
        totals: dict[str, int] = {}
        for row in rows:
            totals[row["candidate_id"]] = totals.get(row["candidate_id"], 0) + int(row["final_voxels"])
            self.assertGreaterEqual(int(row["final_voxels"]), 1)
            self.assertGreaterEqual(int(row["raw_voxels"]), 1)
        self.assertEqual(len(totals), 9)
        self.assertEqual(set(totals.values()), {1728, 5832, 13824})

    def test_fortran_smoke_summary_records_real_passes(self) -> None:
        summary = json.loads((RESULTS / "state_map_fortran_smoke.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["compiler_returncode"], 0)
        self.assertEqual(summary["smoke_returncode"], 0)
        self.assertEqual(summary["case_groups_passed"], 5)
        self.assertTrue(any("sparse_growth_keys=4 capacity=4" in line for line in summary["pass_lines"]))
        text_path = ROOT / summary["output_text"]
        self.assertEqual(hashlib.sha256(text_path.read_bytes()).hexdigest(), summary["output_sha256"])
        self.assertIn("ALL_TESTS_PASSED case_groups=5", text_path.read_text(encoding="ascii"))

    def test_w2_manifest_hashes_match(self) -> None:
        manifest = json.loads((RESULTS / "w2_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["artifacts"]), 28)
        for entry in manifest["artifacts"]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], entry["path"])
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

