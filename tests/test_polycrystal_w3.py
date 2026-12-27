"""W3/M04 displacement-path invariants and artifact checks."""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from pathlib import Path

from src_polycrystal.w3_displacement import (
    boundary_node_sets,
    check_path_kinematics,
    effective_displacements,
    node_coordinates,
    parse_w3_deck,
    resolve_amplitudes,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "polycrystal_w3_m04_displacement_paths.json"
RESULTS = ROOT / "results" / "polycrystal_w3"


class DisplacementPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.amplitudes = resolve_amplitudes(cls.config)
        cls.sets = boundary_node_sets(12)
        cls.coordinates = node_coordinates(12)

    def test_amplitude_shapes_and_zero_start(self) -> None:
        self.assertEqual(len(self.config["paths"]), 4)
        self.assertEqual(len(self.amplitudes["W3_RAMP"]["points"]), 11)
        self.assertEqual(len(self.amplitudes["W3_AX_COS"]["points"]), 21)
        amp = self.amplitudes
        self.assertEqual(amp["W3_RAMP"]["points"][0], [0.0, 0.0])
        self.assertEqual(amp["W3_RAMP"]["points"][-1], [1.0, 1.0])
        self.assertAlmostEqual(amp["W3_AX_COS"]["points"][5][1], 1.0, places=12)
        self.assertAlmostEqual(amp["W3_AX_COS"]["points"][10][1], 2.0, places=12)
        self.assertAlmostEqual(amp["W3_LAT_SIN"]["points"][5][1], 1.0, places=12)
        self.assertAlmostEqual(amp["W3_LAT_SIN"]["points"][15][1], -1.0, places=12)
        for definition in amp.values():
            self.assertAlmostEqual(definition["points"][0][1], 0.0, places=14)

    def test_four_paths_are_well_posed_and_endpoint_exact(self) -> None:
        for path in self.config["paths"]:
            result = check_path_kinematics(path, self.amplitudes, self.sets, self.coordinates)
            self.assertEqual(result["rigid_body_rank"], 6, path["id"])
            self.assertTrue(result["initial_displacements_all_zero"])
            self.assertTrue(result["endpoint_matches_spec"], path["id"])

    def test_nonproportional_loop_has_distinct_phases(self) -> None:
        path = self.config["paths"][3]
        expected = {
            0.0: (0.0, 0.0),
            0.25: (0.006, 0.008),
            0.5: (0.012, 0.0),
            0.75: (0.006, -0.008),
            1.0: (0.0, 0.0),
        }
        for time, pair in expected.items():
            rows = effective_displacements(path, self.amplitudes, time)
            ux = next(row["value"] for row in rows if row["set"] == "W3_XMAX" and row["dof"] == 1)
            uy = next(row["value"] for row in rows if row["set"] == "W3_YMAX" and row["dof"] == 2)
            self.assertAlmostEqual(ux, pair[0], places=12)
            self.assertAlmostEqual(uy, pair[1], places=12)
        ax, lat = expected[0.25]
        # Direction changes: at t=0.25 both components are nonzero, whereas
        # at t=0.5 lateral displacement is zero.
        direction_cosine = ax / math.hypot(ax, lat)
        self.assertLess(abs(direction_cosine), 0.999)
        self.assertEqual(expected[0.5][1], 0.0)
        self.assertLess(expected[0.75][1], 0.0)

    def test_tension_and_compression_have_opposite_signs(self) -> None:
        tension = effective_displacements(self.config["paths"][0], self.amplitudes, 1.0)
        compression = effective_displacements(self.config["paths"][1], self.amplitudes, 1.0)
        self.assertEqual(tension[1]["value"], 0.02)
        self.assertEqual(compression[1]["value"], -0.02)
        shear = effective_displacements(self.config["paths"][2], self.amplitudes, 1.0)
        self.assertEqual(shear[3]["value"], 0.02)


class W3ArtifactTests(unittest.TestCase):
    def test_decks_roundtrip_all_boundary_prescriptions(self) -> None:
        resolved = json.loads((RESULTS / "m04_path_specs_resolved.json").read_text(encoding="utf-8"))
        self.assertEqual(len(resolved["solver_inputs"]), 4)
        for record in resolved["solver_inputs"]:
            path = ROOT / record["deck_path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["deck_sha256"])
            text = path.read_text(encoding="ascii")
            parsed = parse_w3_deck(text)
            self.assertTrue(parsed["step_found"])
            self.assertEqual(len(parsed["boundaries"]), record["boundary_prescription_count"])
            for name in ("W3_XMIN", "W3_XMAX", "W3_YMIN", "W3_YMAX", "W3_ZMIN", "W3_ZMAX"):
                self.assertEqual(len(parsed["sets"][name]), 169)
            self.assertNotIn("** Neutral step for input processing only.", text)
            self.assertIn("*Step, name=W3_", text)
            self.assertIn("nlgeom=YES", text)
            self.assertIn("S, LE, SDV", text)
        self.assertIn("finite", resolved["termination_policy"]["success_criteria"][2])
        self.assertEqual(resolved["termination_policy"]["target_step_time"], 1.0)

    def test_environment_lock_and_manifests_match(self) -> None:
        lock = json.loads((RESULTS / "environment_lock.json").read_text(encoding="utf-8"))
        for package in ("numpy", "scipy", "pandas", "matplotlib", "h5py", "torch"):
            self.assertIsNotNone(lock["packages"][package])
        self.assertTrue(lock["git_head_at_capture"].startswith("2aef843"))
        inputs = json.loads((RESULTS / "w3_input_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(inputs["inputs"]), 8)
        manifest = json.loads((RESULTS / "w3_artifact_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest["artifacts"]), 15)
        for entry in manifest["artifacts"]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], entry["path"])
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["path"])

    def test_fortran_required_key_contract_smoke(self) -> None:
        summary = json.loads((RESULTS / "state_contract_fortran_smoke.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["compiler_returncode"], 0)
        self.assertEqual(summary["smoke_returncode"], 0)
        self.assertEqual(summary["case_groups_passed"], 5)
        self.assertTrue(any("missing_required_key_is_atomic" in line for line in summary["pass_lines"]))
        output = ROOT / summary["output_text"]
        self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), summary["output_sha256"])
        self.assertIn("ALL_W3_TESTS_PASSED case_groups=5", output.read_text(encoding="ascii"))

    def test_abaqus_smoke_summary_is_self_consistent(self) -> None:
        summary = json.loads((RESULTS / "abaqus_w3_solver_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["datachecks"]), 4)
        self.assertTrue(all(item["abaqus_job_completed"] for item in summary["datachecks"]))
        self.assertEqual({item["elements"] for item in summary["datachecks"]}, {1728})
        self.assertEqual({item["nodes"] for item in summary["datachecks"]}, {2197})
        smoke = summary["tension_full_smoke"]
        self.assertTrue(smoke["abaqus_job_completed"])
        self.assertTrue(smoke["sta_analysis_completed_successfully"])
        self.assertTrue(smoke["all_requested_outputs_finite"])
        self.assertEqual(smoke["completed_increments"], 25)
        self.assertEqual(smoke["cutbacks"], 1)
        odb = json.loads((ROOT / smoke["odb_summary"]).read_text(encoding="utf-8"))
        self.assertEqual(smoke["odb_sha256"], odb["source_odb_sha256"])
        self.assertTrue(odb["all_requested_outputs_finite"])
        self.assertEqual(odb["accepted_frames_including_initial"], 26)
        self.assertLess(odb["max_abs_loaded_U1_path_error"], 1.0e-8)
        self.assertLess(odb["max_abs_lower_symmetry_plane_error"], 1.0e-12)
        self.assertGreater(odb["final"]["max_abs_sdv1_to_sdv12"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

