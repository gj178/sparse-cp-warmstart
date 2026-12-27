"""W4/W5 periodic constraints, multi-path runs, mesh study, and scale smoke."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from src_polycrystal.w3_displacement import resolve_amplitudes
from src_polycrystal.w4_periodic import (
    macro_displacements,
    macro_prescription_table,
    parse_periodic_deck,
    periodic_boundary_forest,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "polycrystal_w45_m04_periodic_paths.json"
RESULTS = ROOT / "results" / "polycrystal_w45"


class PeriodicTopologyTests(unittest.TestCase):
    def test_spanning_forest_counts_all_resolutions(self) -> None:
        expected = {
            12: (2197, 866, 397, 469, 1407),
            18: (6859, 1946, 919, 1027, 3081),
            24: (15625, 3458, 1657, 1801, 5403),
        }
        for n, values in expected.items():
            forest = periodic_boundary_forest(n)
            actual = (
                forest["regular_node_count"],
                forest["boundary_node_count"],
                forest["orbit_count"],
                forest["forest_edge_count"],
                forest["equation_count"],
            )
            self.assertEqual(actual, values, n)
            self.assertEqual(forest["forest_edge_count"], forest["boundary_node_count"] - forest["orbit_count"])
            self.assertEqual(forest["equation_count"], 3 * forest["forest_edge_count"])
            ids = {forest["anchor_node_id"], *forest["macro_node_ids"].values()}
            self.assertTrue(all(identifier > forest["regular_node_count"] for identifier in forest["macro_node_ids"].values()))
            self.assertEqual(forest["macro_node_ids"], {"X": n**3 + 3 * n**2 + 3 * n + 2, "Y": n**3 + 3 * n**2 + 3 * n + 3, "Z": n**3 + 3 * n**2 + 3 * n + 4})


class PeriodicMacroPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.amplitudes = resolve_amplitudes(cls.config)

    @staticmethod
    def _map(path: dict, amplitudes: dict, time: float) -> dict[str, float]:
        return {f"{row['axis']}{row['dof']}": row["value"] for row in macro_displacements(path, amplitudes, time)}

    def test_all_nine_reference_dofs_are_controlled(self) -> None:
        for path in self.config["paths"]:
            table = macro_prescription_table(path)
            self.assertEqual(len(table), 9)
            zero = self._map(path, self.amplitudes, 0.0)
            self.assertTrue(all(abs(value) < 1e-14 for value in zero.values()), path["id"])

    def test_tension_compression_and_shear_endpoints(self) -> None:
        tension = self._map(self.config["paths"][0], self.amplitudes, 1.0)
        self.assertEqual(tension["X1"], 0.02)
        self.assertEqual(tension["Y2"], -0.006)
        self.assertEqual(tension["Z3"], -0.006)
        self.assertTrue(all(abs(tension[key]) < 1e-14 for key in ("X2", "X3", "Y1", "Y3", "Z1", "Z2")))
        compression = self._map(self.config["paths"][1], self.amplitudes, 1.0)
        self.assertEqual((compression["X1"], compression["Y2"], compression["Z3"]), (-0.02, 0.006, 0.006))
        shear = self._map(self.config["paths"][2], self.amplitudes, 1.0)
        self.assertEqual(shear["Y1"], 0.02)
        self.assertTrue(all(abs(value) < 1e-14 for key, value in shear.items() if key != "Y1"))

    def test_nonproportional_periodic_loop_samples(self) -> None:
        path = self.config["paths"][3]
        expected = {0.0: (0.0, 0.0), 0.25: (0.006, 0.008), 0.5: (0.012, 0.0), 0.75: (0.006, -0.008), 1.0: (0.0, 0.0)}
        for time, pair in expected.items():
            row = self._map(path, self.amplitudes, time)
            self.assertAlmostEqual(row["X1"], pair[0], places=12)
            self.assertAlmostEqual(row["Y2"], pair[1], places=12)
            self.assertTrue(all(abs(value) < 1e-13 for key, value in row.items() if key not in ("X1", "Y2")))


class PeriodicArtifactTests(unittest.TestCase):
    def test_periodic_decks_roundtrip(self) -> None:
        resolved = json.loads((RESULTS / "m04_periodic_specs_resolved.json").read_text(encoding="utf-8"))
        self.assertEqual(len(resolved["solver_inputs"]), 4)
        for record in resolved["solver_inputs"]:
            path = ROOT / record["deck_path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["deck_sha256"])
            parsed = parse_periodic_deck(path.read_text(encoding="ascii"))
            self.assertEqual(parsed["equations"], record["equation_count"])
            self.assertEqual(parsed["equations"], 1407)
            self.assertEqual(len(parsed["macro_boundaries"]), 9)
            self.assertEqual(parsed["regular_nodes_with_macro"], 2200)
            self.assertTrue(all("W45_MACRO" in row[1] for row in parsed["macro_boundaries"]))

    def test_mesh_input_topology_counts(self) -> None:
        checks = json.loads((RESULTS / "m05_mesh_input_checks.json").read_text(encoding="utf-8"))["checks"]
        self.assertEqual([row["equations"] for row in checks], [1407, 3081, 5403])
        self.assertEqual([row["forest_edges"] for row in checks], [469, 1027, 1801])
        self.assertEqual([row["integration_points"] for row in checks], [13824, 46656, 110592])
        for row in checks:
            path = ROOT / row["deck_path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["deck_sha256"])

    def test_all_periodic_odb_runs_are_finite_and_constrained(self) -> None:
        files = [
            "pbc_coarse30_tension_odb.json",
            "pbc_coarse30_compression_odb.json",
            "pbc_coarse30_shear_odb.json",
            "pbc_coarse30_nonprop_odb.json",
            "pbc_medium30_tension_odb.json",
            "pbc_fine30_tension_odb.json",
        ]
        for name in files:
            record = json.loads((RESULTS / name).read_text(encoding="utf-8"))
            self.assertTrue(record["all_requested_outputs_finite"], name)
            self.assertLess(record["max_abs_macro_reference_displacement_error"], 2e-9, name)
            self.assertLess(record["max_abs_periodic_equation_residual"], 2e-9, name)
            self.assertEqual(record["time_first_last"], [0.0, 1.0])
            self.assertGreater(record["final_local"]["max_abs_sdv1_to_sdv12"], 0.0, name)
        nonprop = json.loads((RESULTS / "pbc_coarse30_nonprop_odb.json").read_text(encoding="utf-8"))
        self.assertEqual(nonprop["accepted_frames_including_initial"], 46)
        self.assertAlmostEqual(sum(nonprop["final_macro_displacements_expected"]["actual"][key] for key in ("X1", "Y2")), 0.0, places=12)

    def test_run_summary_completed_runs(self) -> None:
        summary = json.loads((RESULTS / "abaqus_w45_run_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["coarse_periodic_paths"]), 4)
        self.assertTrue(all(row["abaqus_job_completed"] for row in summary["coarse_periodic_paths"]))
        self.assertTrue(all(row["errors"] == 0 for row in summary["coarse_periodic_paths"]))
        self.assertEqual([row["completed_increments"] for row in summary["coarse_periodic_paths"]], [25, 25, 25, 45])
        mesh = summary["mesh_tension_runs"]
        self.assertEqual([row["level"] for row in mesh], ["coarse", "medium", "fine"])
        self.assertEqual([row["completed_increments"] for row in mesh], [25, 25, 25])
        self.assertEqual([row["abaqus_cpu_s"] for row in mesh], [21.0, 71.0, 173.0])
        self.assertEqual([row["abaqus_wallclock_s"] for row in mesh], [25.0, 99.0, 309.0])

    def test_mesh_study_raw_metrics_and_trend(self) -> None:
        analysis = json.loads((RESULTS / "m05_mesh_analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(analysis["sign_consistency"]["all_four_positive_on_all_three_meshes"])
        counts = analysis["mesh_refinement_improvement_counts"]
        self.assertEqual((counts["medium_abs_error_smaller_than_coarse"], counts["metrics_compared"]), (8, 8))
        comp = analysis["comparisons"]
        self.assertAlmostEqual(comp["coarse_vs_fine"]["final_axial_reaction"]["relative_difference_percent"], 0.216664, places=5)
        self.assertAlmostEqual(comp["medium_vs_fine"]["final_axial_reaction"]["relative_difference_percent"], 0.091624, places=5)
        self.assertAlmostEqual(comp["coarse_vs_fine"]["final_local"]["p99_pointwise_mises"]["relative_difference_percent"], 0.338844, places=5)
        self.assertAlmostEqual(comp["medium_vs_fine"]["final_local"]["p99_pointwise_mises"]["relative_difference_percent"], 0.107428, places=5)
        self.assertLess(comp["coarse_vs_fine"]["global_curve"]["RMSE_over_fine_final_reaction"], 0.0015)
        self.assertLess(comp["medium_vs_fine"]["global_curve"]["RMSE_over_fine_final_reaction"], 0.0007)

    def test_scale_smoke_and_manifest(self) -> None:
        smoke = json.loads((RESULTS / "state_ledger_scale_smoke.json").read_text(encoding="utf-8"))
        self.assertEqual(smoke["status"], "passed")
        self.assertEqual((smoke["keys"], smoke["capacity_after_growth"]), (13824, 16384))
        text = ROOT / smoke["output_text"]
        self.assertEqual(hashlib.sha256(text.read_bytes()).hexdigest(), smoke["output_sha256"])
        self.assertIn("ALL_W45_SCALE_TESTS_PASSED keys=13824 capacity=16384", text.read_text(encoding="ascii"))
        self.assertIn("COUNTERS stage_calls=41472 accepted_key_commits=27648 abandoned_candidates=13824", text.read_text(encoding="ascii"))
        self.assertEqual(smoke["instrumentation_counters"], {"stage_calls": 41472, "accepted_key_commits": 27648, "abandoned_candidates": 13824})
        pools = json.loads((RESULTS / "m06_pool_seed_reservations.json").read_text(encoding="utf-8"))
        self.assertEqual(pools["total_reserved_rves"], 176)
        self.assertTrue(all(pools["checks"].values()))
        self.assertTrue(all(not row["selected_for_run"] and not row["data_generated"] for row in pools["records"]))
        self.assertEqual({row["split_role"] for row in pools["records"]}, {"development", "train", "calibration", "final"})
        manifest = json.loads((RESULTS / "w45_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest["artifacts"]), 34)
        for entry in manifest["artifacts"]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], entry["path"])
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

