"""Meaningful invariants for the week-1 polycrystal artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src_polycrystal.abaqus_export import build_voxel_mesh, parse_generated_deck, write_abaqus_geometry_deck
from src_polycrystal.audit_online_state import run_audit
from src_polycrystal.orientations import (
    bunge_from_rotation_deg,
    cubic_misorientation_deg,
    cubic_symmetry_matrices,
    orientation_diagnostics,
    rotation_from_bunge_deg,
    sample_uniform_so3,
    sample_weak_cube,
)
from src_polycrystal.rve import build_morphology, grain_statistics, interface_statistics, periodic_face_components

ROOT = Path(__file__).resolve().parents[1]


class OrientationTests(unittest.TestCase):
    def test_identity_and_cubic_group(self) -> None:
        identity = rotation_from_bunge_deg(np.array([[0.0, 0.0, 0.0]]))[0]
        np.testing.assert_allclose(identity, np.eye(3), atol=0.0)
        group = cubic_symmetry_matrices()
        self.assertEqual(group.shape, (24, 3, 3))
        np.testing.assert_allclose(np.linalg.det(group), 1.0, atol=1e-15)
        np.testing.assert_allclose(cubic_misorientation_deg(identity), [0.0], atol=1e-7)

    def test_bunge_roundtrip_and_proper_rotations(self) -> None:
        uniform = sample_uniform_so3(500, 2026122701)["angles_deg"]
        weak = sample_weak_cube(500, 2026122702, cube_fraction=0.30, sigma_rad=0.20)["angles_deg"]
        for angles in (uniform, weak):
            matrices = rotation_from_bunge_deg(angles)
            np.testing.assert_allclose(np.einsum("nij,nkj->nik", matrices, matrices), np.broadcast_to(np.eye(3), matrices.shape), atol=1e-13)
            np.testing.assert_allclose(np.linalg.det(matrices), 1.0, atol=1e-13)
            recovered = rotation_from_bunge_deg(bunge_from_rotation_deg(matrices))
            np.testing.assert_allclose(recovered, matrices, atol=1e-12)

    def test_uniform_is_haar_like_on_cos_phi(self) -> None:
        angles = sample_uniform_so3(20000, 2026122701)["angles_deg"]
        cosine = np.cos(np.deg2rad(angles[:, 1]))
        self.assertLess(abs(float(cosine.mean())), 0.025)
        self.assertLess(abs(float(cosine.var()) - 1.0 / 3.0), 0.02)

    def test_weak_cube_is_more_concentrated_and_seeded(self) -> None:
        first = sample_weak_cube(30, 2026122702, cube_fraction=0.30, sigma_rad=0.20)
        second = sample_weak_cube(30, 2026122702, cube_fraction=0.30, sigma_rad=0.20)
        np.testing.assert_array_equal(first["angles_deg"], second["angles_deg"])
        self.assertEqual(int(first["cube_component"].sum()), 7)
        uniform = sample_uniform_so3(30, 2026122701)
        weak_mean = orientation_diagnostics(first["angles_deg"])["misorientation_to_cube_mean_deg"]
        uniform_mean = orientation_diagnostics(uniform["angles_deg"])["misorientation_to_cube_mean_deg"]
        self.assertLess(weak_mean, uniform_mean)


class MorphologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.morphology = build_morphology(30, 10, 20261231)

    def test_partition_is_deterministic_and_complete(self) -> None:
        again = build_morphology(30, 10, 20261231)
        np.testing.assert_array_equal(self.morphology.sites, again.sites)
        np.testing.assert_array_equal(self.morphology.labels, again.labels)
        counts = np.bincount(self.morphology.labels.ravel(), minlength=30)
        self.assertEqual(len(counts), 30)
        self.assertEqual(int(counts.sum()), 1000)
        self.assertEqual((int(counts.min()), int(counts.max())), (15, 65))
        self.assertEqual([len(periodic_face_components(self.morphology.labels, grain)) for grain in range(30)], [1] * 30)

    def test_grain_table_and_periodic_interfaces(self) -> None:
        rows = grain_statistics(self.morphology)
        self.assertEqual([row["grain_id"] for row in rows], list(range(1, 31)))
        self.assertAlmostEqual(sum(float(row["volume_fraction"]) for row in rows), 1.0, places=14)
        interfaces = interface_statistics(self.morphology)
        self.assertEqual(interfaces["boundary_face_count"], 1203)
        self.assertEqual(interfaces["total_face_pair_count"], 3000)
        self.assertAlmostEqual(float(interfaces["grain_boundary_area_on_unit_cube"]), 12.03, places=12)

    def test_every_grain_present_is_enforced(self) -> None:
        # A 2x2x2 grid cannot represent 30 nonempty grains; this must fail
        # instead of silently returning an RVE with missing labels.
        with self.assertRaises(ValueError):
            build_morphology(30, 2, 20261227)
        # This fixed seed has all grains nonempty but one grain is split into
        # disconnected voxel components and must be rejected by the generator.
        with self.assertRaises(ValueError):
            build_morphology(30, 10, 20261227)


class MeshAndDeckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.morphology = build_morphology(30, 10, 20261231)
        cls.mesh = build_voxel_mesh(cls.morphology.labels)
        cls.angles = sample_uniform_so3(30, 2026122701)["angles_deg"]

    def test_mesh_counts_covering_and_connectivity(self) -> None:
        self.assertEqual(self.mesh.nodes.shape, (1331, 3))
        self.assertEqual(self.mesh.connectivity.shape, (1000, 8))
        self.assertEqual(len(np.unique(self.mesh.connectivity)), 1331)
        np.testing.assert_array_equal(self.mesh.connectivity[0], [1, 2, 13, 12, 122, 123, 134, 133])
        np.testing.assert_array_equal(self.mesh.connectivity[-1], [1198, 1199, 1210, 1209, 1319, 1320, 1331, 1330])
        self.assertEqual(int(np.bincount(self.mesh.element_grain_zero_based, minlength=30).sum()), 1000)

    def test_deck_roundtrip_and_orientation_precision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.inp"
            write_abaqus_geometry_deck(
                path,
                self.mesh,
                self.angles,
                rve_id="unit-test",
                morph_seed=20261231,
                orientation_seed=2026122701,
                orientation_name="A_uniform30",
            )
            parsed = parse_generated_deck(path)
            self.assertEqual(len(parsed["nodes"]), 1331)
            self.assertEqual(len(parsed["elements"]), 1000)
            self.assertEqual(len(parsed["materials"]), 30)
            parsed_angles = np.array([row[:3] for row in parsed["materials"]])
            self.assertLess(float(np.max(np.abs(parsed_angles - self.angles))), 1e-9)
            self.assertEqual([int(row[3]) for row in parsed["materials"]], list(range(1, 31)))
            self.assertTrue(all(row[4] == 11.0 and row[5] == 0.0 for row in parsed["materials"]))
            text = path.read_text(encoding="ascii")
            self.assertIn("*Step, name=W1_INPUT_CHECK_ONLY", text)
            self.assertNotIn("*Boundary", text)
            self.assertNotIn("*Cload", text)


class AuditTests(unittest.TestCase):
    def test_capacity_and_payload_findings(self) -> None:
        report = run_audit(ROOT)
        modules = report["predictor_modules"]
        self.assertEqual(len(modules), 5)
        for label, module in modules.items():
            self.assertEqual(module["capacity"], {"element": 1000, "integration_point": 8}, label)
        self.assertEqual(modules["corrected_online_v2_gru"]["recurrent_hidden_bytes"], 8_192_000)
        self.assertEqual(modules["sparse_residual_2d_mlp"]["recurrent_hidden_bytes"], 0)
        allocation = report["upstream_capacity"]["ip_count_allocation"]
        self.assertEqual(allocation["elements"], 270_000_000)
        self.assertEqual(allocation["payload_bytes"], 1_080_000_000)
        self.assertEqual(report["synchronization_scan"]["openmp_or_threadprivate_hits"], [])
        risk_ids = {risk["id"] for risk in report["risks"]}
        self.assertEqual(risk_ids, {f"S01-R{index:02d}" for index in range(1, 9)})


class ArtifactManifestTests(unittest.TestCase):
    def test_w1_manifest_hashes_match_files(self) -> None:
        manifest_path = ROOT / "results" / "polycrystal_w1" / "w1_artifact_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest["artifacts"]), 20)
        for entry in manifest["artifacts"]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            import hashlib

            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], entry["path"])
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

