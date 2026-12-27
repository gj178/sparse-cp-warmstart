"""W16 per-path compact experts, safe gate, and repeated silent timing."""
from __future__ import annotations
import hashlib,json,unittest
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]; W=ROOT/"results/polycrystal_w16"


class W16Tests(unittest.TestCase):
    def test_validation_experts_beat_inherited(self):
        j=json.loads((W/"path_experts_validation_report.json").read_text(encoding="utf-8"))
        expected={"tension":(1.526550555,1.434995221),"compression":(1.553706908,1.465090423),"shear":(1.272929192,1.184171540)}
        for p,(mean,ens) in expected.items():
            self.assertEqual(j["summary"][p]["n_seeds"],5); self.assertAlmostEqual(j["summary"][p]["mean"],mean,places=6); self.assertAlmostEqual(j["five_seed_ensemble"][p]["component_RMSE_MPa"],ens,places=6)
            self.assertLess(j["summary"][p]["mean"],j["inherited_reference"][p]["component_RMSE_MPa"])
            self.assertLess(j["five_seed_ensemble"][p]["component_RMSE_MPa"],j["inherited_reference"][p]["component_RMSE_MPa"])
        self.assertEqual({p:v["selected_seed"] for p,v in j["validation_best_exports"].items()},{"tension":20261224,"compression":20261228,"shear":20261225})

    def test_routed_calibration_newton_and_completion(self):
        j=json.loads((W/"routed_experts_newton_report.json").read_text(encoding="utf-8")); rows={r["path"]:r for r in j["rows"]}
        exp={"tension":-9.954251,"compression":-9.953055,"shear":-7.096284,"nonprop":-0.872259}
        for p,v in exp.items():
            self.assertAlmostEqual(rows[p]["local_change_percent"],v,places=5)
            self.assertEqual(rows[p]["record"]["global_iters"],rows[p]["hybrid"]["global_iters"])
            self.assertEqual(rows[p]["record"]["cutbacks"],1); self.assertEqual(rows[p]["hybrid"]["cutbacks"],1)
            self.assertGreater(rows[p]["hybrid"]["cpu_s"],rows[p]["off"]["cpu_s"])
        self.assertTrue(j["summary"]["all_four_paths_positive_local_work"]); self.assertFalse(j["summary"]["engineering_cpu_net_gain"])
        self.assertFalse(j["decision"]["E01_final_freeze"]); self.assertFalse(j["decision"]["E02_final_run"])

    def test_alternating_silent_timing_and_fixed_counters(self):
        t=json.loads((W/"alternating_timing_report.json").read_text(encoding="utf-8")); self.assertEqual(len(t["pairs"]),3)
        self.assertTrue(t["not_w16_path_expert"]); self.assertIn("W9 distilled GRU32",t["actual_candidate"])
        self.assertEqual(t["superseded_for_w16_claims_by"],"results/polycrystal_w19/tension_matched_timing_report.json")
        self.assertEqual([p["optimized"]["total_cpu_s"] for p in t["pairs"]],[26.,26.,25.]); self.assertEqual([p["off"]["total_cpu_s"] for p in t["pairs"]],[25.,26.,25.])
        self.assertEqual({p["optimized"]["wall_s"] for p in t["pairs"]},{30.}); self.assertEqual({p["off"]["wall_s"] for p in t["pairs"]},{29.})
        counters=t["pairs"][0]["optimized"]["counters"]; self.assertTrue(all(p["optimized"]["counters"]==counters for p in t["pairs"]))
        self.assertEqual(counters,{"accepted_states":345600,"accepted_local_newton_work":3846334,"cache_hits":552960,"cache_misses":345600,"predictor_calls":898560})
        s=json.loads((W/"w16_optimization_summary.json").read_text(encoding="utf-8")); self.assertAlmostEqual(s["alternating_silent_timing_calibration_tension"]["mean_cpu_overhead_s"],1/3,places=6)
        self.assertFalse(s["conclusions"]["repeated_silent_fixed_counter_timing_net_gain"])

    def test_manifest(self):
        m=json.loads((W/"w16_artifact_manifest.json").read_text(encoding="utf-8")); self.assertGreater(len(m["artifacts"]),80)
        for x in m["artifacts"]:
            p=ROOT/x["path"]; self.assertEqual(p.stat().st_size,x["bytes"]); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),x["sha256"],x["path"])


if __name__=="__main__": unittest.main(verbosity=2)
