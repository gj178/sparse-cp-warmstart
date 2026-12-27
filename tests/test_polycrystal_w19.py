"""Post-closure matched silent timing of the actual W16 tension expert."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
W19 = ROOT / "results/polycrystal_w19"


class W19MatchedTimingTests(unittest.TestCase):
    def test_counterbalanced_design_and_exact_timings(self):
        report = json.loads(
            (W19 / "tension_matched_timing_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["design"]["pairs"], 4)
        self.assertEqual(
            report["design"]["orders"],
            [["on", "off"], ["off", "on"], ["on", "off"], ["off", "on"]],
        )
        self.assertEqual(report["summary"]["on_cpu_s"], [27.0, 26.0, 27.0, 26.0])
        self.assertEqual(report["summary"]["off_cpu_s"], [25.0] * 4)
        self.assertEqual(report["summary"]["on_wall_s"], [31.0, 30.0, 31.0, 30.0])
        self.assertEqual(report["summary"]["off_wall_s"], [30.0, 29.0, 29.0, 29.0])
        self.assertEqual(
            report["summary"]["paired_cpu_difference_s"], [2.0, 1.0, 2.0, 1.0]
        )
        self.assertEqual(
            report["summary"]["paired_wall_difference_s"], [1.0, 1.0, 2.0, 1.0]
        )
        self.assertAlmostEqual(report["summary"]["mean_on_cpu_s"], 26.5)
        self.assertAlmostEqual(report["summary"]["mean_paired_cpu_difference_s"], 1.5)
        self.assertAlmostEqual(report["summary"]["mean_paired_wall_difference_s"], 1.25)

    def test_actual_w16_candidate_identity_and_solution(self):
        report = json.loads(
            (W19 / "tension_matched_timing_report.json").read_text(encoding="utf-8")
        )
        expected = {
            "accepted_states": 345600,
            "accepted_local_newton_work": 4184317,
            "cache_hits": 552960,
            "cache_misses": 345600,
            "predictor_calls": 898560,
        }
        self.assertTrue(report["summary"]["fixed_counters_identical_all_on_runs"])
        self.assertEqual(report["summary"]["fixed_counters"], expected)
        self.assertTrue(report["summary"]["all_on_runs_identify_w16_candidate"])
        self.assertTrue(report["summary"]["all_on_runs_within_solution_tolerance"])
        for pair in report["pairs"]:
            on = pair["on"]
            self.assertEqual(on["asset_manifest"]["selected_seed"], 20261224)
            self.assertEqual(
                on["asset_manifest"]["model_sha256"],
                "f7d3dc95314c25700ea72cc25acb7921ffbaa883d832efef607568a193ff4475",
            )
            self.assertEqual(on["counters"], expected)
            self.assertEqual(on["candidate_identity_check"]["expected_w16_local_work"], 4184317)
            self.assertEqual(on["candidate_identity_check"]["observed_local_work"], 4184317)
            self.assertTrue(on["candidate_identity_check"]["passed"])
            self.assertLessEqual(
                on["solution_check"]["max_abs_final_stress_vs_original_capture_MPa"],
                1e-5,
            )
            summary = on["abaqus_solver_summary"]
            self.assertEqual(summary["completed_increments"], 25)
            self.assertEqual(summary["cutbacks"], 1)
            self.assertEqual(summary["global_newton_iterations_including_contact"], 42)

    def test_historical_h32_artifact_is_not_mislabeled_as_w16(self):
        old = json.loads(
            (ROOT / "results/polycrystal_w16/alternating_timing_report.json").read_text(
                encoding="utf-8"
            )
        )
        new = json.loads(
            (W19 / "tension_matched_timing_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(old["status"], "historical_w9_h32_not_w16_path_expert")
        self.assertTrue(old["not_w16_path_expert"])
        self.assertIn("W9 distilled GRU32", old["actual_candidate"])
        self.assertEqual(
            old["superseded_for_w16_claims_by"],
            "results/polycrystal_w19/tension_matched_timing_report.json",
        )
        self.assertEqual(old["pairs"][0]["optimized"]["counters"]["accepted_local_newton_work"], 3846334)
        self.assertEqual(new["summary"]["fixed_counters"]["accepted_local_newton_work"], 4184317)
        source = (ROOT / "src_polycrystal/w16_timing.py").read_text(encoding="utf-8")
        self.assertIn("from .w10_s06 import run as run_optimized", source)
        self.assertIn("not the W16 path-specific", source)

    def test_manifest_hashes_match_files(self):
        manifest = json.loads(
            (W19 / "w19_artifact_manifest.json").read_text(encoding="utf-8")
        )
        self.assertGreaterEqual(len(manifest["artifacts"]), 40)
        for entry in manifest["artifacts"]:
            path = ROOT / entry["path"]
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["path"])
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                entry["sha256"],
                entry["path"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
