"""W10-W11 review, compact students, S06 safety, power and D09 start."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/polycrystal_w10"


class W10W11Tests(unittest.TestCase):
    def test_m07_review_is_pending_not_falsely_signed(self):
        j = json.loads((R / "m07_evidence_review_packet.json").read_text(encoding="utf-8"))
        self.assertEqual(j["status"], "internal_evidence_review_complete_independent_signatures_pending")
        self.assertTrue(all(v["decision"] == "pending" for v in j["signatures"].values()))
        self.assertTrue(any("universal or multi-path acceleration" in x for x in j["claim_boundary"]["not_supported"]))

    def test_d08_five_students_dispersion(self):
        j = json.loads((R / "d08_student_seed_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(j["rows"]), 5)
        self.assertEqual([r["seed"] for r in j["rows"]], [20261224, 20261225, 20261226, 20261227, 20261228])
        self.assertTrue(all(r["parameters"] == 6342 for r in j["rows"]))
        s = j["validation_component_RMSE_MPa"]
        self.assertAlmostEqual(s["mean"], 1.041230607, places=6)
        self.assertAlmostEqual(s["sample_sd_ddof1"], 0.013486883, places=8)
        self.assertAlmostEqual(s["min"], 1.017792583, places=8)
        self.assertAlmostEqual(s["max"], 1.052270293, places=8)
        for row in j["rows"]:
            self.assertTrue((ROOT / row["model"]).is_file())
            self.assertNotIn("PC-RVE-FINAL-A-002", row["train_rve_ids"] + row["validation_rve_ids"])

    def test_s06_index_local_source_and_real_runs(self):
        source = (R / "s06_generated/online_predict.f").read_text(encoding="ascii")
        self.assertNotIn("cur_el=", source)
        self.assertNotIn("cache_hits=cache_hits", source)
        self.assertIn("cache_hit_count(noel,npt)", source)
        self.assertIn("call_kinc(noel,npt)", source)
        self.assertIn("cached_dstran(noel,npt,:)", source)
        self.assertIn("online_add_iter(noel,npt,it)", source)
        self.assertTrue(all(len(line) <= 132 for line in source.splitlines()))
        cpsolver = (R / "s06_generated/cpsolver.f").read_text(encoding="ascii")
        self.assertIn("call CP_Dunne(noel, npt, matid, phaid,", cpsolver)
        self.assertNotIn("online_add_iter(iter)", cpsolver)
        self.assertNotIn("online_add_iter(iterinverse)", cpsolver)
        u = (R / "s06_generated/onlineU.f").read_text(encoding="ascii")
        self.assertIn("set_call_context(NOEL,NPT,KINC,DSTRAN(1:6))", u)
        a = json.loads((R / "s06/s06_serial_c1/run_summary.json").read_text(encoding="utf-8"))
        b = json.loads((R / "s06/s06_parallel_c2/run_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(a["fixed_counter_lines"], b["fixed_counter_lines"])
        self.assertEqual(a["fixed_counter_lines"][0], {"accepted_states": 345600, "accepted_local_newton_work": 3846334, "cache_hits": 552960, "cache_misses": 345600, "predictor_calls": 898560})
        for d in (a, b):
            self.assertEqual(d["abaqus_solver_summary"]["completed_increments"], 25)
            self.assertEqual(d["abaqus_solver_summary"]["cutbacks"], 1)
            self.assertEqual(d["abaqus_solver_summary"]["global_newton_iterations_including_contact"], 42)
            self.assertLess(d["solution_check"]["max_abs_final_stress_vs_original_capture_MPa"], 1e-5)
        self.assertEqual(a["cpus_requested"], 1)
        self.assertEqual(b["cpus_requested"], 2)
        self.assertEqual(a["abaqus_solver_summary"]["total_cpu_s"], 27.0)
        self.assertEqual(b["abaqus_solver_summary"]["total_cpu_s"], 29.0)
        self.assertEqual(b["abaqus_solver_summary"]["wallclock_reported_s"], 19.0)

    def test_s07_no_go_and_d07_pool_gap(self):
        s = json.loads((R / "s07_timebox_decision.json").read_text(encoding="utf-8"))
        self.assertEqual(s["status"], "closed_no_go_for_further_kernel_rewrite_in_W11")
        d = json.loads((R / "d07_power_report.json").read_text(encoding="utf-8"))
        self.assertEqual(d["conservative_planning_target"]["independent_rves_per_final_texture_path_stratum"], 10)
        gap = d["final_pool_gap"]
        self.assertEqual(gap["remaining_unopened_A_uniform"], 8)
        self.assertEqual(gap["additional_preoutcome_A_uniform_RVEs_needed"], 2)
        self.assertIn("not estimable as a positive effect", d["engineering_endpoint"]["power_status"])
        self.assertEqual(d["R3_decision"]["decision"], "pending")

    def test_d09_first_compression_capture(self):
        s = json.loads((R / "d09/capture/capture_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["path_id"], "W5_UNIAXIAL_COMPRESSION")
        self.assertEqual(s["rve_id"], "PC-RVE-TRAIN-A-001")
        self.assertEqual(s["shape"], {"accepted_increments": 25, "elements": 1728, "ip_per_element": 8})
        self.assertTrue(s["checks"]["all_finite"])
        self.assertEqual(s["checks"]["previous_stress_vs_next_accepted_truth_max_abs_MPa"], 0.0)
        with h5py.File(ROOT / s["hdf5"], "r") as h:
            tr = h["trajectories"]["PC-RVE-TRAIN-A-001__W5_UNIAXIAL_COMPRESSION"]
            self.assertEqual(tr["input_raw"].shape, (25, 1728, 8, 30))
            self.assertEqual(tr["target_raw"].shape, (25, 1728, 8, 6))
            truth = tr["truth_stress_global"][:].astype(float)
            self.assertLess(float(np.mean(truth[-1, ..., 0])), 0.0)
            self.assertTrue(np.isfinite(tr["input_raw"][0]).all())
        self.assertIn("shear/nonproportional", s["scope"])

    def test_manifest(self):
        m = json.loads((R / "w10_w11_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(m["artifacts"]), 30)
        for item in m["artifacts"]:
            path = ROOT / item["path"]
            self.assertEqual(path.stat().st_size, item["bytes"])
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            self.assertEqual(digest.hexdigest(), item["sha256"], item["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
