"""W5 patch test, macro-stress-free uniaxial, logging, gates, and RVE sweep."""

from __future__ import annotations

import gzip
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "polycrystal_w5"


class PatchAndUniaxialTests(unittest.TestCase):
    def test_homogeneous_cubic_elastic_patch(self) -> None:
        result = json.loads((RESULTS / "patch_test_result.json").read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "passed")
        self.assertTrue(all(result["checks"].values()))
        self.assertLess(result["max_abs_component_difference_MPa"], 1e-4)
        self.assertLess(result["mises_absolute_difference_MPa"], 2e-5)
        self.assertLess(result["max_abs_spatial_deviation_any_component_MPa"], 1e-10)
        self.assertLess(result["max_abs_sdv"], 1e-12)
        self.assertLess(result["macro_error"], 1e-12)
        self.assertLess(result["periodic_equation_residual"], 2e-12)

    def test_uniaxial_macro_stress_condition_frees_lateral_traction(self) -> None:
        specs = json.loads((RESULTS / "w5_uniaxial_specs_resolved.json").read_text(encoding="utf-8"))
        self.assertEqual(specs["condition"]["prescribed_macro_dofs"], ["X1", "X2", "X3", "Y3"])
        self.assertEqual(specs["condition"]["free_macro_dofs"], ["Y1", "Y2", "Z1", "Z2", "Z3"])
        for name, sign in (("uniaxial_tension_odb.json", 1.0), ("uniaxial_compression_odb.json", -1.0)):
            d = json.loads((RESULTS / name).read_text(encoding="utf-8"))
            self.assertTrue(d["all_requested_outputs_finite"])
            self.assertEqual(d["accepted_frames_including_initial"], 26)
            self.assertEqual(d["time_first_last"], [0.0, 1.0])
            self.assertLess(d["max_abs_macro_reference_displacement_error"], 2e-9)
            self.assertLess(d["max_abs_periodic_equation_residual"], 2e-9)
            actual = d["final_macro_displacements_expected"]["actual"]
            self.assertGreater(sign * actual["X1"], 0.0199)
            self.assertLess(abs(actual["Y1"]), 0.003)
            self.assertLess(abs(actual["Y2"]), 0.02)
            self.assertLess(abs(actual["Z1"]), 0.003)
            self.assertLess(abs(actual["Z2"]), 0.01)
            self.assertLess(abs(actual["Z3"]), 0.02)
            self.assertGreater(abs(actual["Y2"]), 0.001)
            self.assertGreater(abs(actual["Z3"]), 0.001)
            reactions = d["final_macro_reference_reactions"]
            for free_dof in ("Y1", "Y2", "Z1", "Z2", "Z3"):
                self.assertLess(abs(reactions[free_dof]), 1e-10, (name, free_dof))
            mean = d["final_local"]["mean_cauchy_stress_components_MPa"]
            self.assertGreater(sign * mean[0], 160.0)
            for component in mean[1:]:
                self.assertLess(abs(component), 0.02, name)
            self.assertGreater(d["final_local"]["max_abs_sdv1_to_sdv12"], 0.05)


class InstrumentationTests(unittest.TestCase):
    def test_per_call_log_is_traceable_and_physically_equivalent(self) -> None:
        s = json.loads((RESULTS / "w5_iter_log_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["status"], "passed_real_plastic_run_with_per_call_log")
        self.assertEqual(s["log"]["rows_call_records"], 857088)
        self.assertEqual(s["log"]["unique_element_ip_keys"], 13824)
        self.assertEqual(s["log"]["kinc_min_max"], [1, 25])
        self.assertEqual(s["work"]["total_local_newton_iterations_all_calls"], 4383306)
        self.assertEqual(s["work"]["positive_iteration_calls"], 843264)
        self.assertEqual(s["work"]["zero_iteration_calls"], 13824)
        self.assertEqual(s["work"]["max_iterations_in_one_call"], 15)
        self.assertAlmostEqual(s["work"]["mean_iterations_per_positive_call"], 5.1980233948, places=9)
        self.assertEqual(s["per_key_aggregate"]["rows"], 13824)
        self.assertEqual(s["per_key_aggregate"]["total_calls_min_max_equal"], [62, 62])
        self.assertTrue(all(value for key, value in s["physical_equivalence_offline_vs_instrumented"].items() if key != "accepted_frames"))
        compressed = RESULTS / "w5_iter_log.csv.gz"
        self.assertEqual(hashlib.sha256(compressed.read_bytes()).hexdigest(), s["log"]["gzip_sha256"])
        with gzip.open(compressed, "rt", encoding="utf-8", newline="") as handle:
            header = handle.readline().strip()
            first = handle.readline().strip()
            last = None
            for last in handle:
                pass
        self.assertEqual(header, "call_id,kstep,kinc,element,integration_point,local_iterations_sum,iteration_segments,pnewdt")
        self.assertTrue(first.startswith("1,1,1,1,1,0,0,"))
        self.assertTrue(last.startswith("857088,1,25,1728,8,5,1,"))


class GateAndSweepTests(unittest.TestCase):
    def test_gate_is_explicitly_unsigned_post_observation_proposal(self) -> None:
        g = json.loads((RESULTS / "convergence_gate_evaluation.json").read_text(encoding="utf-8"))
        c = json.loads((ROOT / "configs" / "polycrystal_w5_convergence_gate_proposal.json").read_text(encoding="utf-8"))
        self.assertEqual(c["R2_signature"]["decision"], "pending")
        self.assertIsNone(c["R2_signature"]["reviewer"])
        self.assertEqual(g["official_status"], "pending_R2_signature_no_official_pass_or_fail")
        self.assertTrue(g["medium_candidate_would_pass_if_signed_unchanged"])
        self.assertEqual(g["medium_failed_metrics"], [])
        self.assertFalse(g["coarse_example_would_pass"])
        self.assertEqual(set(g["coarse_failed_metrics"]), {"mean_pointwise_mises_MPa", "p95_pointwise_mises", "mean_abs_sdv", "max_pointwise_mises", "max_abs_sdv"})
        self.assertIn("after viewing", c["provenance_warning"])

    def test_grain_count_and_independent_rve_sweep(self) -> None:
        d = json.loads((RESULTS / "grain_independent_rve_analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(set(d["cases"]), {"GC030", "GC060", "GC100", "IND030"})
        for case in d["cases"].values():
            self.assertTrue(case["execution_completed"])
            self.assertEqual((case["completed_increments"], case["cutbacks"], case["errors"], case["accepted_frames"]), (25, 1, 0, 26))
            self.assertTrue(case["all_outputs_finite"])
            self.assertLess(case["max_equation_residual"], 2e-9)
        diffs = d["differences_from_original_30"]
        self.assertAlmostEqual(diffs["GC060_vs_GC030"]["final_axial_generalized_reaction"]["relative_difference_percent"], -0.252, places=2)
        self.assertAlmostEqual(diffs["GC100_vs_GC030"]["mean_mises_MPa"]["relative_difference_percent"], -0.871, places=2)
        self.assertAlmostEqual(diffs["IND030_vs_GC030"]["final_axial_generalized_reaction"]["relative_difference_percent"], -0.619, places=2)
        self.assertAlmostEqual(diffs["IND030_vs_GC030"]["mean_mises_MPa"]["relative_difference_percent"], -6.095, places=2)
        self.assertAlmostEqual(diffs["IND030_vs_GC030"]["mean_abs_sdv"]["relative_difference_percent"], -5.344, places=2)
        self.assertGreater(diffs["IND030_vs_GC030"]["max_abs_sdv"]["relative_difference_percent"], 12.0)

    def test_w5_manifest_hashes_match(self) -> None:
        manifest = json.loads((RESULTS / "w5_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest["artifacts"]), 35)
        for entry in manifest["artifacts"]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["path"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], entry["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

