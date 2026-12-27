"""W14 validation-only path-balanced distillation optimization."""
from __future__ import annotations
import hashlib,json,unittest
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]; W=ROOT/"results/polycrystal_w14"


class W14Tests(unittest.TestCase):
    def test_five_seed_improvement_and_limits(self):
        j=json.loads((W/"optimized_validation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(j["seeds"]),5)
        self.assertTrue(j["assessment"]["recipe_improved"])
        self.assertFalse(j["assessment"]["student_beats_inherited_on_ordinary_three"])
        self.assertFalse(j["assessment"]["enters_final_or_real_Newton"])
        changes=j["relative_change_vs_W13_student_mean"]
        for p,change in changes.items(): self.assertLess(change,-0.14,p)
        m=j["student_mean_sd_by_path"]; self.assertAlmostEqual(m["tension"]["mean"],2.88099670,places=5); self.assertAlmostEqual(m["shear"]["mean"],2.25730762,places=5); self.assertAlmostEqual(m["nonprop"]["mean"],7.26773148,places=5)
        ens=j["student_ensemble"]; self.assertAlmostEqual(ens["nonprop"]["component_RMSE_MPa"],6.38983926,places=5)
        for p in ("tension","compression","shear"): self.assertLess(j["inherited_reference"][p]["inherited_singlecell_five_ensemble"]["component_RMSE_MPa"],ens[p]["component_RMSE_MPa"])
        for seed in j["seeds"]:
            self.assertTrue((ROOT/seed["model"]).is_file())
            obj=torch.load(ROOT/seed["model"],map_location="cpu",weights_only=False)
            self.assertEqual(obj["teacher_paths"],["tension","compression","shear"])
            self.assertEqual(obj["nonprop_target"],"accepted hard truth")

    def test_manifest(self):
        m=json.loads((W/"w14_artifact_manifest.json").read_text(encoding="utf-8")); self.assertGreater(len(m["artifacts"]),20)
        for x in m["artifacts"]:
            p=ROOT/x["path"]; self.assertEqual(p.stat().st_size,x["bytes"]); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),x["sha256"])


if __name__=="__main__": unittest.main(verbosity=2)
