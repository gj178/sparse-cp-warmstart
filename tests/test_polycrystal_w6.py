"""W6 uniaxial validation, v2 logger events/timing, R3 design, R2 packet, M06 pools."""

from __future__ import annotations

import gzip
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "polycrystal_w6"


class W6ValidationTests(unittest.TestCase):
    def test_uniaxial_multimesh_results(self) -> None:
        d = json.loads((RESULTS / "uniaxial_validation_analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(set(d["meshes"]), {"coarse", "medium", "fine"})
        for level, m in d["meshes"].items():
            self.assertTrue(m["abaqus_job_completed"], level)
            self.assertTrue(m["sta_completed_successfully"], level)
            self.assertEqual((m["max_completed_increment"], m["cutbacks"], m["errors"]), (25, 1, 0), level)
            self.assertTrue(m["all_outputs_finite"], level)
            self.assertLess(m["max_equation_residual"], 2e-9, level)
            self.assertLess(m["mean_transverse_or_shear_stress_abs_max_MPa"], 0.02, level)
            self.assertGreater(m["mean_S11_MPa"], 160)
        self.assertEqual([d["meshes"][k]["abaqus_cpu_s"] for k in ("coarse", "medium", "fine")], [24.0, 88.0, 236.0])
        md = d["mesh_relative_differences"]["medium_vs_fine"]
        cd = d["mesh_relative_differences"]["coarse_vs_fine"]
        self.assertAlmostEqual(md["final_generalized_axial_reaction"]["relative_difference_percent"], 1.1182, places=3)
        self.assertAlmostEqual(md["mean_mises_MPa"]["relative_difference_percent"], 1.3980, places=3)
        self.assertAlmostEqual(md["p99_mises_MPa"]["relative_difference_percent"], 0.7848, places=3)
        self.assertAlmostEqual(md["max_abs_sdv"]["relative_difference_percent"], -10.3137, places=3)
        self.assertAlmostEqual(cd["final_generalized_axial_reaction"]["relative_difference_percent"], 2.668, places=2)
        metrics = ["final_generalized_axial_reaction", "mean_S11_MPa", "mean_mises_MPa", "std_mises_MPa", "p95_mises_MPa", "p99_mises_MPa", "max_mises_MPa", "mean_abs_sdv", "max_abs_sdv"]
        self.assertTrue(all(abs(md[k]["relative_difference_percent"]) < abs(cd[k]["relative_difference_percent"]) for k in metrics))

    def test_independent_rve_pilot_variation(self) -> None:
        d = json.loads((RESULTS / "uniaxial_validation_analysis.json").read_text(encoding="utf-8"))
        for case in ("R0", "I1", "I2", "I3"):
            m = d["independent_rves_R0_I1_I2_I3"][case]
            self.assertTrue(m["abaqus_job_completed"], case)
            self.assertEqual((m["max_completed_increment"], m["cutbacks"], m["errors"]), (25, 1, 0), case)
            self.assertTrue(m["all_outputs_finite"], case)
        cv = d["independent_variation"]
        self.assertAlmostEqual(cv["final_generalized_axial_reaction"]["cv_fraction"] * 100, 3.743, places=2)
        self.assertAlmostEqual(cv["mean_mises_MPa"]["cv_fraction"] * 100, 3.361, places=2)
        self.assertAlmostEqual(cv["p99_mises_MPa"]["cv_fraction"] * 100, 1.903, places=2)
        self.assertGreater(cv["final_generalized_axial_reaction"]["cv_fraction"] * 100, 1.1182)
        self.assertGreater(cv["mean_mises_MPa"]["cv_fraction"] * 100, 1.3980)


class W6InstrumentationTests(unittest.TestCase):
    def test_v2_accept_events_timing_and_equivalence(self) -> None:
        d = json.loads((RESULTS / "w6_instrumentation_analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(d["log"]["rows"], 857088)
        self.assertEqual((d["log"]["sweeps"], d["log"]["sweep_size"]), (62, 13824))
        self.assertEqual(d["accepted_event_tokens"]["accepted_events"], 25)
        self.assertEqual(d["accepted_event_tokens"]["sweeps_by_tag"], {"accepted_final_sweep": 25, "nonfinal_or_rejected_trial_sweep": 37})
        t = d["total"]
        self.assertEqual(t["local_iterations"], 4383306)
        self.assertEqual(t["accepted_final_sweep_calls"], 345600)
        self.assertEqual(t["accepted_final_sweep_iterations"], 1717023)
        self.assertEqual(t["nonfinal_or_rejected_trial_calls"], 511488)
        self.assertEqual(t["nonfinal_or_rejected_trial_iterations"], 2666283)
        self.assertEqual(t["accepted_final_sweep_iterations"] + t["nonfinal_or_rejected_trial_iterations"], t["local_iterations"])
        self.assertEqual(d["timing"]["sum_wall_us"], 15823000)
        self.assertEqual((d["timing"]["nonzero_calls"], d["timing"]["zero_resolution_calls"]), (15814, 841274))
        self.assertEqual(d["gates"], {"gate_checked_calls": 0, "gate_active_calls": 0, "prediction_used_calls": 0, "status": "columns and w6_iter_gate hook exist; this offline constitutive run has no neural predictor attached, so all remain zero. No real neural activation claim."})
        self.assertTrue(all(d["physical_equivalence_offline_vs_v2"].values()))
        compressed = RESULTS / "w6_iter_log_v2.csv.gz"
        self.assertEqual(hashlib.sha256(compressed.read_bytes()).hexdigest(), d["log"]["gzip_sha256"])
        with gzip.open(compressed, "rt", encoding="utf-8", newline="") as handle:
            header = handle.readline().strip()
        self.assertEqual(header, "call_id,kstep,kinc,element,integration_point,local_iterations_sum,iteration_segments,wall_us,gate_checked,gate_active,prediction_used,pnewdt")


class W6DesignAndGovernanceTests(unittest.TestCase):
    def test_r3_pilot_design_is_unsigned_proposal(self) -> None:
        d = json.loads((RESULTS / "r3_pilot_variance_design.json").read_text(encoding="utf-8"))
        self.assertEqual(d["independent_unit"], "whole RVE")
        self.assertEqual(d["pilot"]["n_independent_rves"], 4)
        self.assertEqual(d["provisional_design_proposal"]["minimum_independent_rves_per_final_grain_texture_path_stratum"], 10)
        self.assertEqual(d["R3_signature"]["decision"], "pending")
        self.assertIn("13,824 IP", " ".join(d["provisional_design_proposal"]["recommended_analysis"]))
        cv = d["metric_pilot_statistics"]["mean_mises_MPa"]["pilot_cv"]
        self.assertAlmostEqual(cv * 100, 3.361, places=2)

    def test_m06_candidate_pools_nonoverlapping_not_data(self) -> None:
        m = json.loads((RESULTS / "m06_candidate_pool_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["candidate_counts"], {"development": 4, "train": 16, "calibration": 20, "final": 20})
        self.assertEqual(m["total_candidate_rves"], 60)
        self.assertTrue(m["leakage_audit"]["unique_rve_ids"])
        self.assertTrue(m["leakage_audit"]["unique_120_seeds"])
        self.assertFalse(m["leakage_audit"]["same_rve_in_multiple_roles"])
        self.assertFalse(m["leakage_audit"]["data_generated_for_these_pool_slots"])
        self.assertTrue(all(not r["data_generated"] and not r["final_split_frozen"] for r in m["records"]))
        self.assertEqual(len({r["rve_id"] for r in m["records"]}), 60)
        self.assertEqual(len({r["morphology_seed"] for r in m["records"]}), 60)
        self.assertEqual(len({r["orientation_seed"] for r in m["records"]}), 60)

    def test_r2_uniaxial_packet_pending_and_consistent(self) -> None:
        p = json.loads((RESULTS / "r2_uniaxial_gate_review_packet.json").read_text(encoding="utf-8"))
        self.assertEqual(p["official_status"], "pending_R2_R3_signature_no_official_pass")
        self.assertEqual(p["R2_signature"]["decision"], "pending")
        self.assertTrue(p["medium_would_pass_all_if_signed"])
        self.assertEqual(len(p["coarse_would_fail_metrics_if_signed"]), 8)
        self.assertNotIn("p99_mises_MPa", p["coarse_would_fail_metrics_if_signed"])
        self.assertIn("after observing", p["provenance_warning"])
        self.assertEqual(len(p["evaluations"]["medium"]["rows"]), 9)

    def test_w6_manifest(self) -> None:
        m = json.loads((RESULTS / "w6_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(m["artifacts"]), 35)
        for e in m["artifacts"]:
            p = ROOT / e["path"]
            self.assertTrue(p.is_file(), e["path"])
            self.assertEqual(p.stat().st_size, e["bytes"], e["path"])
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), e["sha256"], e["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

