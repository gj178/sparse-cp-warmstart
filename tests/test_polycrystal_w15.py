"""W15 calibration-only multipath Newton diagnostic and blocked final gate."""
from __future__ import annotations
import hashlib,json,unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; W=ROOT/"results/polycrystal_w15"


class W15Tests(unittest.TestCase):
    def test_calibration_pairs_and_gate(self):
        j=json.loads((W/"w15_calibration_newton_report.json").read_text(encoding="utf-8"))
        rows={r["path"]:r for r in j["rows"]}; self.assertEqual(set(rows),{"tension","compression","shear","nonprop"})
        expected={"tension":-1.385704,"compression":-2.350275,"shear":-2.522565,"nonprop":7.143801}
        for p,v in expected.items():
            self.assertAlmostEqual(rows[p]["local_change_percent"],v,places=5)
            self.assertEqual(rows[p]["record_global_iters"],rows[p]["hybrid_global_iters"])
            self.assertEqual(rows[p]["record_cutbacks"],1); self.assertEqual(rows[p]["hybrid_cutbacks"],1)
            self.assertLess(rows[p]["hybrid_final_stress_max_abs_diff_MPa"],1e-5)
        self.assertEqual(rows["nonprop"]["expert"],"distill5"); self.assertGreater(rows["nonprop"]["hybrid_local"],rows["nonprop"]["record_local"])
        for p in ("tension","compression","shear"): self.assertEqual(rows[p]["expert"],"inherited_single"); self.assertLess(rows[p]["hybrid_local"],rows[p]["record_local"])
        d=j["decision"]; self.assertFalse(d["E01_final_protocol_frozen"]); self.assertFalse(d["E02_new_final_outcomes_run"]); self.assertIn("not demonstrated",d["calibration_real_newton_local_utility"])
        for p in rows.values():
            rec=next((W/"newton").glob(f"cal_{p['path']}_{p['expert']}_record/run_summary.json")); hyb=next((W/"newton").glob(f"cal_{p['path']}_{p['expert']}_hybrid/run_summary.json"))
            self.assertTrue(json.loads(rec.read_text())["success"]); self.assertTrue(json.loads(hyb.read_text())["success"])

    def test_manifest(self):
        m=json.loads((W/"w15_artifact_manifest.json").read_text(encoding="utf-8")); self.assertGreater(len(m["artifacts"]),40)
        for x in m["artifacts"]:
            p=ROOT/x["path"]; self.assertEqual(p.stat().st_size,x["bytes"]); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),x["sha256"],x["path"])

    def test_safe_predictor_optimization(self):
        j=json.loads((W/"safe_predictor_optimization_report.json").read_text(encoding="utf-8"))
        rows={r["label"]:r for r in j["nonprop_calibration_experiments"]}
        self.assertAlmostEqual(rows["cal_nonprop_distill5_hybrid"]["local_change_vs_record_percent"],7.143801,places=5)
        opt=rows["cal_nonprop_distill5_hybrid_pre000478_a025"]
        self.assertEqual(opt["used_fraction"],0.25); self.assertEqual(opt["cpu_s"],64.0); self.assertEqual(opt["wall_s"],72.0)
        self.assertAlmostEqual(opt["local_change_vs_record_percent"],-0.872259,places=5)
        self.assertEqual(rows["cal_nonprop_off"]["cpu_s"],50.0); self.assertGreater(opt["cpu_s"],rows["cal_nonprop_off"]["cpu_s"])
        self.assertFalse(j["decision"]["E01_final_freeze"])


if __name__=="__main__": unittest.main(verbosity=2)
