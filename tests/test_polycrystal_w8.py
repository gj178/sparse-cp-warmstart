"""W8 D03-D06: frozen split, poly training, real Newton and manifest."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/polycrystal_w8"
D = ROOT / "data_polycrystal_w8"


class W8Tests(unittest.TestCase):
    def test_d03_frozen_split_and_independent_captures(self):
        s = json.loads((R / "d03_frozen_split.json").read_text(encoding="utf-8"))
        self.assertEqual(len(s["records"]), 60)
        self.assertEqual(len({r["rve_id"] for r in s["records"]}), 60)
        active = [r for r in s["records"] if r["active_in_w8_pilot"]]
        self.assertEqual(len(active), 5)
        self.assertEqual(s["active_counts"], {"train": 2, "validation": 1, "calibration": 1, "final": 1})
        self.assertNotIn("DEV-R0-UNIAXIAL", {r["rve_id"] for r in active})
        self.assertEqual(len({seed for r in active for seed in (r["morphology_seed"], r["orientation_seed"])}), 10)
        for row in active:
            capture = json.loads((R / "capture" / row["rve_id"] / "capture_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(capture["role"], row["d03_role"])
            self.assertEqual(capture["shape"]["accepted_increments"], 25)
            self.assertEqual(capture["shape"]["input_raw"], [25, 1728, 8, 30])
            self.assertEqual(capture["shape"]["target_raw"], [25, 1728, 8, 6])
            self.assertTrue(capture["checks"]["all_finite"])
            self.assertEqual(capture["checks"]["previous_stress_vs_next_accepted_truth_max_abs_MPa"], 0.0)
            path = ROOT / capture["hdf5"]
            self.assertEqual(path.stat().st_size, capture["hdf5_bytes"])
            with h5py.File(path, "r") as h:
                tr = h["trajectories"][row["rve_id"]]
                self.assertEqual(tr["input_raw"].shape, (25, 1728, 8, 30))
                self.assertEqual(tr["target_raw"].shape, (25, 1728, 8, 6))
                self.assertTrue(np.isfinite(tr["input_raw"][0]).all())
                self.assertTrue(np.isfinite(tr["target_raw"][-1]).all())

    def test_train_only_normalizer_and_five_models(self):
        n = json.loads((D / "normalizer_d03_train_only_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(n["fit_rve_ids"], ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"])
        self.assertEqual(n["rows"], 691200)
        self.assertEqual(len(n["input_mean"]), 30)
        self.assertEqual(len(n["input_scale"]), 30)
        self.assertEqual(len(n["target_mean"]), 6)
        self.assertGreater(max(abs(x) for x in n["target_mean"]), 2.0)
        vals = []
        for seed in (20261224, 20261225, 20261226, 20261227, 20261228):
            m = json.loads((R / "training" / f"seed{seed}_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(m["train_rve_ids"], ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"])
            self.assertEqual(m["validation_rve_ids"], ["PC-RVE-TRAIN-A-003"])
            self.assertEqual(m["parameters"], 18822)
            self.assertTrue(m["best_and_final_validation"]["all_finite"])
            vals.append(m["best_and_final_validation"]["component_RMSE_MPa"])
            obj = torch.load(ROOT / m["model"], map_location="cpu", weights_only=False)
            self.assertEqual(obj["kind"], "polycrystal_online_consistent_v1")
            self.assertEqual(set(obj["train_rve_ids"]), set(m["train_rve_ids"]))
            self.assertNotIn("PC-RVE-CALIBRATION-A-001", obj["train_rve_ids"])
            self.assertNotIn("PC-RVE-FINAL-A-001", obj["train_rve_ids"])
        self.assertEqual(len(vals), 5)
        self.assertGreaterEqual(min(vals), 1.02)
        self.assertLessEqual(max(vals), 1.04)

    def test_open_loop_final_and_sparse_mlp(self):
        e = json.loads((R / "evaluation/increment_metrics.json").read_text(encoding="utf-8"))
        by_role = {row["role"]: row for row in e["rows"]}
        final = by_role["final"]
        self.assertEqual(final["rve_id"], "PC-RVE-FINAL-A-001")
        self.assertAlmostEqual(final["poly_ensemble"]["component_RMSE_MPa"], 0.986285408, places=6)
        self.assertAlmostEqual(final["inherited_singlecell_zero_shot_ensemble"]["component_RMSE_MPa"], 1.633579674, places=6)
        self.assertAlmostEqual(final["persistence_zero_increment"]["component_RMSE_MPa"], 4.796471570, places=6)
        self.assertLess(final["poly_ensemble"]["component_RMSE_MPa"], 1.05)
        self.assertGreater(final["relative_component_rmse_reduction_vs_inherited_ensemble"], 0.39)
        self.assertAlmostEqual(by_role["validation"]["poly_ensemble"]["component_RMSE_MPa"], 0.979458759, places=6)
        self.assertAlmostEqual(by_role["calibration"]["poly_ensemble"]["component_RMSE_MPa"], 0.969204023, places=6)
        self.assertAlmostEqual(final["sparse_mlp24_primary"]["component_RMSE_MPa"], 2.964684787, places=6)
        mlp = json.loads((R / "training/sparse_mlp24_seed20261226_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(mlp["parameters"], 894)
        self.assertEqual(mlp["train_rve_ids"], ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"])

    def test_calibrated_gate_and_real_newton_work(self):
        gate = json.loads((R / "gate_selection_calibration.json").read_text(encoding="utf-8"))
        self.assertFalse(gate["final_rve_used_for_threshold"])
        self.assertAlmostEqual(gate["selected_std_cutoff_MPa"], 0.276672007, places=8)
        self.assertAlmostEqual(gate["calibration_gate_open"]["coverage"], 0.5, places=4)
        n = json.loads((R / "newton/real_newton_summary.json").read_text(encoding="utf-8"))
        jobs = n["jobs"]
        for role, off_label, rec_label, unc_label, gate_label, mlp_label, glob in [
            ("cal", "cal_off", "cal_rec", "cal_gru_u", "cal_gate", "cal_mlp", 42),
            ("final", "final_off", "final_rec", "final_gru_u", "final_gate", "final_mlp", 40),
        ]:
            off, rec = jobs[off_label], jobs[rec_label]
            unc, gated, mlp = jobs[unc_label], jobs[gate_label], jobs[mlp_label]
            for doc in (off, rec, unc, gated, mlp):
                self.assertTrue(doc["success"])
                self.assertEqual(doc["abaqus_solver_summary"]["completed_increments"], 25)
                self.assertEqual(doc["abaqus_solver_summary"]["cutbacks"], 1)
                self.assertEqual(doc["abaqus_solver_summary"]["global_newton_iterations_including_contact"], glob)
                self.assertLess(doc["solution_check"]["max_abs_final_stress_vs_original_abaqus_capture_MPa"], 1e-5)
            base = rec["prediction_and_local_newton"]["local_newton_work_sum"]
            self.assertEqual(rec["prediction_and_local_newton"]["used_calls"], 0)
            self.assertEqual(unc["prediction_and_local_newton"]["used_calls"], 345600)
            self.assertLess(unc["prediction_and_local_newton"]["local_newton_work_sum"], 0.82 * base)
            self.assertTrue(0.90 * base < gated["prediction_and_local_newton"]["local_newton_work_sum"] < 0.95 * base)
            self.assertGreater(mlp["prediction_and_local_newton"]["local_newton_work_sum"], base)
            # Inference dominates: both GRU hybrid and MLP are slower than predictor-off.
            self.assertGreater(unc["abaqus_solver_summary"]["total_cpu_s"], 3.5 * off["abaqus_solver_summary"]["total_cpu_s"])
            self.assertGreater(mlp["abaqus_solver_summary"]["total_cpu_s"], off["abaqus_solver_summary"]["total_cpu_s"])
        self.assertLess(jobs["final_gate"]["prediction_and_local_newton"]["used_fraction"], 0.50)

    def test_fortran_export_parity_and_manifest(self):
        p = json.loads((R / "fortran_poly_parity.json").read_text(encoding="utf-8"))
        self.assertEqual(len(p["cases"]), 2)
        for c in p["cases"]:
            self.assertEqual(c["rows"], 345600)
            self.assertLess(c["max_abs_component_difference_MPa"], 1e-4)
            self.assertTrue(c["passes_1e_minus_4_MPa"])
            self.assertGreater(c["pearson"], 0.999999)
        m = json.loads((R / "w8_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(m["artifacts"]), 70)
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
