"""W9 inference optimization and reserved-RVE confirmation."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/polycrystal_w9"


class W9Tests(unittest.TestCase):
    def test_protocol_and_confirmation_capture(self):
        p = json.loads((R / "w9_optimization_protocol.json").read_text(encoding="utf-8"))
        d03 = json.loads((ROOT / "results/polycrystal_w8/d03_frozen_split.json").read_text(encoding="utf-8"))
        reserved = next(r for r in d03["records"] if r["rve_id"] == "PC-RVE-FINAL-A-002")
        self.assertEqual(p["new_confirmation_rve"]["rve_id"], "PC-RVE-FINAL-A-002")
        self.assertEqual(p["new_confirmation_rve"]["morphology_seed"], reserved["morphology_seed"])
        self.assertFalse(reserved["active_in_w8_pilot"])
        self.assertEqual(reserved["d03_role"], "final")
        s = json.loads((R / "capture/PC-RVE-FINAL-A-002/capture_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["protocol_sha256"], hashlib.sha256((R / "w9_optimization_protocol.json").read_bytes()).hexdigest())
        self.assertEqual(s["shape"], {"accepted_increments": 25, "elements": 1728, "ip_per_element": 8, "input_raw": [25, 1728, 8, 30], "target_raw": [25, 1728, 8, 6]})
        self.assertTrue(s["checks"]["all_finite"])
        self.assertEqual(s["checks"]["previous_stress_vs_next_accepted_truth_max_abs_MPa"], 0.0)
        with h5py.File(ROOT / s["hdf5"], "r") as h:
            tr = h["trajectories"]["PC-RVE-FINAL-A-002"]
            self.assertEqual(tr.attrs["role"], "untouched_confirmation")
            self.assertTrue(np.isfinite(tr["input_raw"][0]).all())
            self.assertTrue(np.isfinite(tr["truth_stress_global"][-1]).all())

    def test_compact_students_validation_and_assets(self):
        m16 = json.loads((R / "students/compact_gru16_seed20261224_metrics.json").read_text(encoding="utf-8"))
        m32 = json.loads((R / "students/compact_gru32_seed20261224_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(m16["parameters"], 2406)
        self.assertEqual(m32["parameters"], 6342)
        self.assertEqual(m16["train_rve_ids"], ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"])
        self.assertEqual(m32["validation_rve_ids"], ["PC-RVE-TRAIN-A-003"])
        self.assertGreater(m16["validation"]["component_RMSE_MPa"], 1.4)
        self.assertLess(m32["validation"]["component_RMSE_MPa"], 1.025)
        self.assertLess(m32["validation"]["component_RMSE_MPa"], m16["validation"]["component_RMSE_MPa"])
        obj = torch.load(ROOT / m32["model"], map_location="cpu", weights_only=False)
        self.assertEqual(obj["kind"], "polycrystal_w9_distilled_compact_gru")
        self.assertEqual(obj["hidden"], 32)
        self.assertEqual(obj["teacher_seeds"], [20261224, 20261225, 20261226, 20261227, 20261228])
        self.assertNotIn("PC-RVE-FINAL-A-002", obj["train_rve_ids"] + obj["validation_rve_ids"])
        asset = json.loads((R / "assets/poly_compact_gru32_seed20261224/asset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(asset["checkpoint_sha256"], m32["model_sha256"])
        self.assertTrue((R / "assets/poly_compact_gru32_seed20261224/gru_model_0.bin").is_file())

    def test_student_offline_generalization(self):
        e = json.loads((R / "students/compact_gru32_offline_evaluation.json").read_text(encoding="utf-8"))
        by_role = {row["role"]: row for row in e["rows"]}
        self.assertAlmostEqual(by_role["calibration"]["component_RMSE_MPa"], 1.014032364, places=6)
        self.assertAlmostEqual(by_role["final002"]["component_RMSE_MPa"], 1.023173213, places=6)
        self.assertLess(by_role["final002"]["component_RMSE_MPa"], 1.05)
        self.assertGreater(by_role["final002"]["max_abs_MPa"], 10.0)

    def test_real_inference_ablation_and_confirmation(self):
        s = json.loads((R / "optimization_summary.json").read_text(encoding="utf-8"))
        rows = {row["label"]: row for row in s["rows"]}
        # Exact x-cache repeats never occur.
        self.assertEqual(rows["cal_single25_cached"]["cache_stats"]["hits"], 0)
        self.assertEqual(rows["cal_ensemble_cached"]["cache_stats"]["hits"], 0)
        # Per-increment first-call cache has known, large reuse and preserves a real Newton saving.
        self.assertEqual(rows["cal_student32_early"]["cache_stats"]["hits"], 552960)
        self.assertEqual(rows["cal_student32_early"]["cache_stats"]["misses"], 345600)
        self.assertEqual(rows["cal_student32_early"]["cache_stats"]["hit_fraction"], 552960 / 898560)
        self.assertLess(rows["cal_student32_early"]["local_reduction_vs_W8_cal_rec_percent"], -0.17)
        self.assertLess(rows["cal_student16_once"]["local_reduction_vs_W8_cal_rec_percent"], -0.08)
        self.assertLess(rows["cal_student16_once"]["total_cpu_s"], rows["cal_single25_u"]["total_cpu_s"])
        # Warm-up truncation breaks recurrent state and is rejected.
        self.assertLess(rows["cal_student32_skip2"]["local_reduction_all_increments_percent"], -2.0)
        self.assertGreater(rows["cal_student32_skip2"]["local_reduction_all_increments_percent"], -3.0)
        # Production silent variant removes report-writing overhead.
        self.assertEqual(rows["cal_student32_early"]["total_cpu_s"], 30.0)
        self.assertEqual(rows["cal_student32_silent"]["total_cpu_s"], 26.0)
        self.assertIsNone(rows["cal_student32_silent"]["cache_stats"])
        self.assertEqual(rows["confirm_student32_silent"]["total_cpu_s"], 26.0)
        self.assertEqual(rows["final002_off"]["total_cpu_s"], 25.0)
        self.assertEqual(rows["confirm_student32_silent"]["global_newton_iterations"], 41)
        self.assertEqual(rows["final002_off"]["global_newton_iterations"], 41)
        self.assertEqual(rows["confirm_student32_silent"]["cutbacks"], 1)
        self.assertLess(rows["confirm_student32_silent"]["final_stress_max_abs_diff_MPa"], 1e-5)

    def test_manifest(self):
        m = json.loads((R / "w9_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(m["artifacts"]), 50)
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
