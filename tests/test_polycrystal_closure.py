"""W17-W18 closure claims, statistics, figures and release candidate."""
from __future__ import annotations
import hashlib,json,unittest,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; C=ROOT/"results/polycrystal_closure"


class ClosureTests(unittest.TestCase):
    def test_claim_ledger_is_bounded_and_pending(self):
        j=json.loads((C/"claim_ledger.json").read_text(encoding="utf-8")); self.assertEqual(len(j["claims"]),11)
        ids={c["id"] for c in j["claims"]}; self.assertEqual(ids,{f"C{i:02d}" for i in range(1,12)})
        self.assertTrue(all(v["decision"]=="pending" for v in j["signatures"].values()))
        c7=next(c for c in j["claims"] if c["id"]=="C07"); self.assertIn("跳过非比例75%",c7["claim"])
        c10=next(c for c in j["claims"] if c["id"]=="C10"); self.assertEqual(c10["direction"],"boundary")
        c9=next(c for c in j["claims"] if c["id"]=="C09"); self.assertIn("实际W16拉伸路径专家",c9["claim"])
        c11=next(c for c in j["claims"] if c["id"]=="C11"); self.assertEqual(c11["direction"],"measurement_correction"); self.assertIn("W9旧H32",c11["claim"])
        for c in j["claims"]:
            for e in c["evidence"]:
                p=ROOT/e["path"]; self.assertTrue(p.is_file()); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),e["sha256"])

    def test_statistical_scope_and_cost(self):
        s=json.loads((C/"statistical_scope.json").read_text(encoding="utf-8")); self.assertEqual(s["inventory"]["real_Newton_RVEs"],1); self.assertEqual(s["inventory"]["timing_RVEs"],1); self.assertEqual(s["inventory"]["untouched_final_RVEs_generated"],0)
        self.assertEqual(s["matched_timing_repeated_pairs"]["paired_cpu_differences_s"],[2.0,1.0,2.0,1.0]); self.assertEqual(s["matched_timing_repeated_pairs"]["paired_wall_differences_s"],[1.0,1.0,2.0,1.0])
        self.assertEqual(s["matched_timing_repeated_pairs"]["w16_silent_cpu_s"],[27.0,26.0,27.0,26.0]); self.assertEqual(s["matched_timing_repeated_pairs"]["off_cpu_s"],[25.0]*4)
        self.assertIn("not independent RVE population draws",s["matched_timing_repeated_pairs"]["note"])
        self.assertEqual(s["historical_w9_h32_timing"]["paired_cpu_differences_s"],[1.0,0.0,0.0])
        c=json.loads((C/"cost_decomposition.json").read_text(encoding="utf-8")); rows={r["path"]:r for r in c["rows"]}
        self.assertIn("per-state diagnostic logs",c["measurement_mode"])
        self.assertAlmostEqual(c["matched_silent_w19_tension"]["summary"]["mean_paired_cpu_difference_s"],1.5)
        self.assertEqual(c["matched_silent_w19_tension"]["summary"]["fixed_counters"]["accepted_local_newton_work"],4184317)
        self.assertEqual([rows[p]["net_hybrid_over_off_s"] for p in ["tension","compression","shear","nonprop"]],[7.0,7.0,8.0,14.0])
        self.assertEqual([rows[p]["global_iterations_record"] for p in ["tension","compression","shear","nonprop"]],[42,42,35,83])
        self.assertTrue(all(r["global_iterations_record"]==r["global_iterations_hybrid"] for r in c["rows"]))

    def test_figures_report_release_and_manifest(self):
        report=ROOT/"docs/polycrystal_closure/polycrystal_methods_boundary_report_zh.md"; text=report.read_text(encoding="utf-8"); self.assertIn("工程净加速",text); self.assertIn("不能据此宣称通用加速",text); self.assertIn("W19对实际W16验证最佳拉伸专家",text); self.assertIn("不能全部归因于固定推理成本",text)
        builder=(ROOT/"src_polycrystal/build_closure.py").read_text(encoding="utf-8"); self.assertIn('w16_bars[3].set_hatch("///")',builder); self.assertIn("Hatched green: W14 safe gate for nonprop",builder); self.assertIn('f"{-r[\'local_change_percent\']:.2f}%"',builder); self.assertIn("W19 matched silent timing: actual W16 tension expert",builder)
        fm=json.loads((C/"figure_source_manifest.json").read_text(encoding="utf-8")); self.assertEqual(len(fm["figures"]),8)
        for x in fm["figures"]+fm["data"]:
            p=ROOT/x["file"]; self.assertTrue(p.is_file()); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),x["sha256"])
        rel=json.loads((C/"release_candidate_manifest.json").read_text(encoding="utf-8")); z=C/"polycrystal_boundary_release_candidate.zip"; self.assertEqual(z.stat().st_size,rel["archive_bytes"]); self.assertEqual(hashlib.sha256(z.read_bytes()).hexdigest(),rel["archive_sha256"])
        with zipfile.ZipFile(z) as h:
            names=set(h.namelist()); self.assertIn("SHA256SUMS.txt",names); self.assertIn("docs/polycrystal_closure/polycrystal_methods_boundary_report_zh.md",names); self.assertIn("docs/polycrystal_w19/w19_matched_silent_timing_zh.md",names); self.assertIn("results/polycrystal_w19/tension_matched_timing_report.json",names); self.assertNotIn("manuscript/JCS_manuscript_editable.docx",names); self.assertFalse(any(n.lower().endswith((".dll",".obj",".pt",".h5")) for n in names))
        m=json.loads((C/"closure_manifest.json").read_text(encoding="utf-8")); self.assertGreaterEqual(len(m["artifacts"]),20)
        for x in m["artifacts"]:
            p=ROOT/x["path"]; self.assertEqual(p.stat().st_size,x["bytes"]); self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),x["sha256"],x["path"])


if __name__=="__main__": unittest.main(verbosity=2)
