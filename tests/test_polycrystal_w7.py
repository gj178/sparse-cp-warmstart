"""W7/W8 D01 capture, D02 zero-shot, S04 parity."""
from __future__ import annotations
import hashlib,json,unittest
from pathlib import Path
import h5py
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"/"polycrystal_w7"
class W7Tests(unittest.TestCase):
    def test_d01_hdf5_features(self):
        s=json.loads((R/"d01_capture_summary.json").read_text()); p=ROOT/s["hdf5"]["path"]
        self.assertEqual(s["status"],"accepted_live_capture_converted_to_hdf5")
        self.assertEqual(s["shape"],{"accepted_increments":25,"elements":1728,"ip_per_element":8,"sequences_element_ip":13824,"input_raw":[25,1728,8,30],"target_raw":[25,1728,8,6],"G":[25,1728,8,3,3]})
        self.assertEqual(s["checks"]["captured_prev_stress_vs_next_accepted_truth_max_abs_MPa"],0.0)
        self.assertTrue(s["checks"]["all_finite"])
        self.assertEqual(p.stat().st_size,s["hdf5"]["bytes"])
        with h5py.File(p,"r") as h:
            t=h["trajectories"]["DEV-R0-UNIAXIAL"]
            self.assertEqual(t["input_raw"].shape,(25,1728,8,30)); self.assertEqual(t["target_raw"].shape,(25,1728,8,6))
    def test_d02_zero_shot(self):
        z=json.loads((R/"d02_zero_shot_metrics.json").read_text())
        self.assertEqual(z["status"],"evaluated_frozen_pretrained_v3_models_no_tuning")
        self.assertEqual(len(z["per_model"]),5)
        for m in z["per_model"].values(): self.assertTrue(m["all_finite"]); self.assertLess(m["component_RMSE_MPa"],2.0); self.assertGreater(m["component_RMSE_MPa"],1.5)
        self.assertLess(z["ensemble_mean_five"]["component_RMSE_MPa"],z["persistence_zero_increment"]["component_RMSE_MPa"])
        self.assertAlmostEqual(z["ensemble_mean_five"]["component_RMSE_MPa"],1.63351,places=4)
    def test_s04_parity_passes_after_hencky_factor_fix(self):
        p=json.loads((R/"s04_online_parity.json").read_text())
        self.assertEqual(p["status"],"passed_numerical_tolerance")
        self.assertEqual(p["rows_compared"],345600); self.assertTrue(p["passes_1e_minus_4_MPa"])
        self.assertLess(p["max_abs_component_difference_MPa"],1e-4)
        self.assertLess(p["RMSE_component_difference_MPa"],1e-5)
        self.assertGreater(p["pearson_all_logged_components"],0.999999)
    def test_manifest(self):
        m=json.loads((R/"w7_artifact_manifest.json").read_text()); self.assertEqual(len(m["artifacts"]),17)
        for e in m["artifacts"]:
            p=ROOT/e["path"]; self.assertEqual(p.stat().st_size,e["bytes"]); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),e["sha256"])
if __name__=="__main__": unittest.main(verbosity=2)
