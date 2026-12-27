"""W12-W13 four-family data, train-only normalization, and G13 screen."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/polycrystal_w12"
D = ROOT / "data_polycrystal_w12"


class W12W13Tests(unittest.TestCase):
    def test_registry_four_paths_four_roles(self):
        j = json.loads((R / "d09_multipath_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(j["status"], "four_paths_four_active_roles_complete")
        self.assertEqual(j["counts"], {"trajectories": 16, "train": 8, "validation": 4, "calibration": 4})
        self.assertEqual(sorted({r["path_key"] for r in j["records"]}), ["compression", "nonprop", "shear", "tension"])
        self.assertEqual(len({(r["rve_id"], r["path_key"]) for r in j["records"]}), 16)
        for r in j["records"]:
            self.assertTrue((ROOT / r["hdf5"]).is_file(), r["hdf5"])
            self.assertEqual(r["sha256"], hashlib.sha256((ROOT / r["hdf5"]).read_bytes()).hexdigest())

    def test_normalizer_is_train_only_and_rows_close(self):
        n = json.loads((D / "normalizer_multipath_train_only_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(n["fit_rve_ids"], ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"])
        self.assertEqual(n["fit_path_keys"], ["tension", "compression", "shear", "nonprop"])
        self.assertEqual(n["rows"], 3317760)
        self.assertEqual(len(n["rows_by_train_trajectory"]), 8)
        self.assertTrue(all(v["role"] == "train" for v in n["provenance"]))
        self.assertGreater(n["target_scale"][0], 80.0)
        self.assertLess(n["target_scale"][-1], 6.0)
        self.assertTrue(all(x > 0 for x in n["input_scale"] + n["target_scale"]))

    def test_shape_and_nonproportional_tail(self):
        expected = {"tension": 25, "compression": 25, "shear": 25, "nonprop": 45}
        for r in json.loads((R / "d09_multipath_registry.json").read_text(encoding="utf-8"))["records"]:
            if r["role"] != "validation":
                continue
            with h5py.File(ROOT / r["hdf5"], "r") as h:
                tr = h["trajectories"][r["trajectory_id"]]
                self.assertEqual(tr["input_raw"].shape, (expected[r["path_key"]], 1728, 8, 30))
                self.assertEqual(tr["target_raw"].shape, (expected[r["path_key"]], 1728, 8, 6))
                self.assertTrue(np.isfinite(tr["input_raw"][0]).all())
                if r["path_key"] == "nonprop":
                    rms = float(np.sqrt(np.mean(tr["target_raw"][:].astype(float) ** 2)))
                    self.assertGreater(rms, 50.0)

    def test_five_multipath_students_and_g13_failure(self):
        j = json.loads((R / "w13_multipath_gate_report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(j["seeds"]), 5)
        self.assertEqual([r["seed"] for r in j["seeds"]], [20261224, 20261225, 20261226, 20261227, 20261228])
        mean = j["validation_summary_mean_sd"]
        self.assertAlmostEqual(mean["tension"]["component_RMSE_MPa"]["mean"], 3.97760458, places=5)
        self.assertAlmostEqual(mean["compression"]["component_RMSE_MPa"]["mean"], 3.89523697, places=5)
        self.assertAlmostEqual(mean["shear"]["component_RMSE_MPa"]["mean"], 3.61699705, places=5)
        self.assertAlmostEqual(mean["nonprop"]["component_RMSE_MPa"]["mean"], 8.50872231, places=5)
        self.assertFalse(j["G13_passed"])
        self.assertGreaterEqual(len(j["G13_fail_reasons"]), 3)
        base = j["ensemble_baselines"]
        for p in ("tension", "compression", "shear"):
            self.assertLess(base[p]["inherited_singlecell_five_ensemble"]["component_RMSE_MPa"], base[p]["W13_five_student_ensemble"]["component_RMSE_MPa"])
        self.assertLess(base["nonprop"]["W13_five_student_ensemble"]["component_RMSE_MPa"], base["nonprop"]["persistence_zero"]["component_RMSE_MPa"])
        for r in j["seeds"]:
            self.assertTrue((ROOT / r["model"]).is_file())
            self.assertGreater(r["overall"]["max_abs_component_error_MPa"], 60.0)

    def test_final_pool_proposal_pending_no_data(self):
        p = json.loads((R / "d07_final_pool_amendment_proposal.json").read_text(encoding="utf-8"))
        self.assertEqual(p["R3_signature"]["decision"], "pending")
        self.assertEqual([r["rve_id"] for r in p["proposed_final_rves"]], ["PC-RVE-FINAL-A-011", "PC-RVE-FINAL-A-012"])
        self.assertTrue(all(not r["data_generated"] and not r["final_split_frozen"] for r in p["proposed_final_rves"]))
        m06 = json.loads((ROOT / "results/polycrystal_w6/m06_candidate_pool_manifest.json").read_text(encoding="utf-8"))
        used = {x[k] for x in m06["records"] for k in ("morphology_seed", "orientation_seed")}
        new = {x[k] for x in p["proposed_final_rves"] for k in ("morphology_seed", "orientation_seed")}
        self.assertFalse(used & new)

    def test_manifest(self):
        m = json.loads((R / "w12_w13_artifact_manifest.json").read_text(encoding="utf-8"))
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
