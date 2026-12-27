"""Executable semantic checks for the S02/W2 reference state machine."""

from __future__ import annotations

import copy
import unittest

from src_polycrystal.state_machine import (
    InvalidTransitionError,
    MissingPredictionError,
    QuarantinedKeyError,
    ReferenceStateMachine,
    SnapshotError,
    StateKey,
)


class StateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.machine = ReferenceStateMachine("gru-test-fingerprint", (0.0, 0.0))
        self.a1 = StateKey("trajectory-A", 1001, 8)
        self.a2 = StateKey("trajectory-A", 1001, 9)
        self.a3 = StateKey("trajectory-A", 5000, 3)
        self.b1 = StateKey("trajectory-B", 1, 1)

    def test_calls_are_staged_and_only_accept_commits(self) -> None:
        attempt = self.machine.begin_attempt(step=1, increment=1)
        r1 = self.machine.evaluate(attempt.token, self.a1, lambda base: (base[0] + 1.0, base[1] + 2.0))
        r2 = self.machine.evaluate(attempt.token, self.a3, lambda base: (10.0, 20.0))
        r3 = self.machine.evaluate(attempt.token, self.b1, lambda base: (-1.0, -2.0))
        self.assertTrue(r1.valid and r2.valid and r3.valid)
        self.assertIsNone(self.machine.committed(self.a1))
        self.assertEqual(self.machine.accepted_generation, 0)
        receipt = self.machine.accept_attempt(attempt.token, required_keys=[self.a1, self.a3, self.b1])
        self.assertEqual(receipt.accepted_generation, 1)
        self.assertEqual(receipt.committed_keys, (self.a1, self.a3, self.b1))
        self.assertEqual(self.machine.committed(self.a1).payload, (1.0, 2.0))
        self.assertEqual(self.machine.committed(self.a3).payload, (10.0, 20.0))
        self.assertEqual(self.machine.committed(self.b1).payload, (-1.0, -2.0))
        self.assertIsNone(self.machine.committed(self.a2))
        self.assertIsNone(self.machine.active_attempt)

    def test_repeated_calls_read_committed_base_and_latest_revision_wins(self) -> None:
        first = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(first.token, self.a1, lambda base: (base[0] + 1.0, base[1] + 2.0))
        self.machine.accept_attempt(first.token)

        second = self.machine.begin_attempt(step=1, increment=2)
        seen_bases: list[tuple[float, ...]] = []

        def record(base: tuple[float, ...]) -> tuple[float, ...]:
            seen_bases.append(base)
            return base[0] + 10.0, base[1] + 20.0

        early = self.machine.evaluate(second.token, self.a1, record)
        late = self.machine.evaluate(second.token, self.a1, record)
        self.assertEqual(seen_bases, [(1.0, 2.0), (1.0, 2.0)])
        self.assertEqual((early.revision, late.revision), (1, 2))
        self.assertEqual(self.machine.committed(self.a1).payload, (1.0, 2.0))
        self.assertEqual(self.machine.staged(second.token, self.a1).payload, (11.0, 22.0))
        receipt = self.machine.accept_attempt(second.token, required_keys=[self.a1])
        self.assertEqual(receipt.committed_keys, (self.a1,))
        self.assertEqual(self.machine.committed(self.a1).payload, (11.0, 22.0))
        self.assertEqual(self.machine.committed(self.a1).epoch.accepted_generation, 2)
        self.assertEqual(self.machine.metrics()["staged_replacements"], 1)

    def test_rejected_cutback_attempt_rolls_back_and_new_token_rebuilds(self) -> None:
        first = self.machine.begin_attempt(step=1, increment=1, label="accepted")
        self.machine.evaluate(first.token, self.a1, lambda base: (1.0, 1.0))
        self.machine.accept_attempt(first.token)

        failed = self.machine.begin_attempt(step=1, increment=2, label="too_large")
        self.machine.evaluate(failed.token, self.a1, lambda base: (999.0, 999.0))
        self.machine.evaluate(failed.token, self.a2, lambda base: (888.0, 888.0))
        self.machine.abandon_attempt(failed.token, reason="cutback_requested")
        self.assertEqual(self.machine.committed(self.a1).payload, (1.0, 1.0))
        self.assertIsNone(self.machine.committed(self.a2))
        self.assertIsNone(self.machine.staged(failed.token, self.a1))
        with self.assertRaises(InvalidTransitionError):
            self.machine.evaluate(failed.token, self.a1, lambda base: base)

        retried = self.machine.begin_attempt(step=1, increment=2, label="cutback")
        self.assertGreater(retried.token, failed.token)
        self.machine.evaluate(retried.token, self.a1, lambda base: (base[0] + 1.0, base[1] + 1.0))
        self.machine.accept_attempt(retried.token, required_keys=[self.a1])
        self.assertEqual(self.machine.committed(self.a1).payload, (2.0, 2.0))
        self.assertEqual(self.machine.accepted_generation, 2)
        self.assertEqual(self.machine.metrics()["attempts_abandoned"], 1)

    def test_latest_invalid_call_blocks_old_candidate_and_quarantines_only_its_key(self) -> None:
        first = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(first.token, self.a1, lambda base: (1.0, 2.0))
        self.machine.accept_attempt(first.token)

        suspect = self.machine.begin_attempt(step=1, increment=2)
        good_a1 = self.machine.evaluate(suspect.token, self.a1, lambda base: (3.0, 4.0))
        good_a2 = self.machine.evaluate(suspect.token, self.a2, lambda base: (5.0, 6.0))
        self.assertTrue(good_a1.valid and good_a2.valid)

        def explode(base: tuple[float, ...]) -> tuple[float, ...]:
            raise FloatingPointError("nonfinite trial")

        bad_a1 = self.machine.evaluate(suspect.token, self.a1, explode)
        self.assertFalse(bad_a1.valid)
        self.assertEqual(bad_a1.revision, 2)
        self.assertIn("FloatingPointError", bad_a1.reason)
        receipt = self.machine.accept_attempt(suspect.token, required_keys=[self.a1, self.a2])
        self.assertEqual(receipt.quarantined_keys, (self.a1,))
        self.assertEqual(receipt.committed_keys, (self.a2,))
        self.assertEqual(self.machine.committed(self.a2).payload, (5.0, 6.0))
        with self.assertRaises(QuarantinedKeyError):
            self.machine.committed(self.a1)
        next_attempt = self.machine.begin_attempt(step=1, increment=3)
        with self.assertRaises(QuarantinedKeyError):
            self.machine.evaluate(next_attempt.token, self.a1, lambda base: base)
        self.machine.abandon_attempt(next_attempt.token, reason="test_cleanup")

        self.machine.reset_key(self.a1, reason="operator_explicit_reset")
        self.assertIsNone(self.machine.committed(self.a1))
        reset_attempt = self.machine.begin_attempt(step=1, increment=4)
        seen: list[tuple[float, ...]] = []
        self.machine.evaluate(reset_attempt.token, self.a1, lambda base: seen.append(base) or (7.0, 8.0))
        self.assertEqual(seen, [(0.0, 0.0)])
        self.machine.accept_attempt(reset_attempt.token, required_keys=[self.a1])
        self.assertEqual(self.machine.committed(self.a1).payload, (7.0, 8.0))

    def test_nan_output_is_invalid_and_does_not_enter_commit(self) -> None:
        attempt = self.machine.begin_attempt(step=2, increment=1)
        receipt = self.machine.evaluate(attempt.token, self.b1, lambda base: (float("nan"), 1.0))
        self.assertFalse(receipt.valid)
        self.assertIn("NaN", receipt.reason)
        committed = self.machine.accept_attempt(attempt.token, required_keys=[self.b1])
        self.assertEqual(committed.committed_keys, ())
        self.assertEqual(committed.quarantined_keys, (self.b1,))
        self.assertIsNone(self.machine._committed.get(self.b1))

    def test_missing_required_key_is_atomic_and_retryable_in_same_attempt(self) -> None:
        attempt = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(attempt.token, self.a1, lambda base: (1.0, 2.0))
        with self.assertRaises(MissingPredictionError):
            self.machine.accept_attempt(attempt.token, required_keys=[self.a1, self.a2])
        self.assertEqual(self.machine.accepted_generation, 0)
        self.assertIsNone(self.machine.committed(self.a1))
        self.assertEqual(self.machine.active_attempt.token, attempt.token)
        self.assertEqual(self.machine.staged(attempt.token, self.a1).revision, 1)
        self.machine.evaluate(attempt.token, self.a2, lambda base: (3.0, 4.0))
        receipt = self.machine.accept_attempt(attempt.token, required_keys=[self.a1, self.a2])
        self.assertEqual(receipt.committed_keys, (self.a1, self.a2))

    def test_closed_or_duplicate_accept_tokens_cannot_mutate_state(self) -> None:
        attempt = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(attempt.token, self.a1, lambda base: (1.0, 1.0))
        self.machine.accept_attempt(attempt.token)
        generation = self.machine.accepted_generation
        with self.assertRaises(InvalidTransitionError):
            self.machine.accept_attempt(attempt.token)
        with self.assertRaises(InvalidTransitionError):
            self.machine.abandon_attempt(attempt.token, reason="late")
        with self.assertRaises(InvalidTransitionError):
            self.machine.evaluate(attempt.token, self.a1, lambda base: (2.0, 2.0))
        self.assertEqual(self.machine.accepted_generation, generation)
        self.assertEqual(self.machine.committed(self.a1).payload, (1.0, 1.0))

    def test_global_reset_invalidates_open_attempt_and_all_history(self) -> None:
        first = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(first.token, self.a1, lambda base: (4.0, 5.0))
        self.machine.accept_attempt(first.token)
        open_attempt = self.machine.begin_attempt(step=1, increment=2)
        self.machine.evaluate(open_attempt.token, self.a1, lambda base: (6.0, 7.0))
        self.machine.reset_all(reason="new_material_point")
        self.assertEqual(self.machine.accepted_generation, 0)
        self.assertIsNone(self.machine.active_attempt)
        self.assertIsNone(self.machine.committed(self.a1))
        with self.assertRaises(InvalidTransitionError):
            self.machine.evaluate(open_attempt.token, self.a1, lambda base: base)
        fresh = self.machine.begin_attempt(step=1, increment=1)
        self.assertGreater(fresh.token, open_attempt.token)
        seen: list[tuple[float, ...]] = []
        self.machine.evaluate(fresh.token, self.a1, lambda base: seen.append(base) or (1.0, 1.0))
        self.assertEqual(seen, [(0.0, 0.0)])

    def test_reset_key_invalidates_only_its_open_candidate(self) -> None:
        attempt = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(attempt.token, self.a1, lambda base: (1.0, 1.0))
        self.machine.evaluate(attempt.token, self.a2, lambda base: (2.0, 2.0))
        self.machine.reset_key(self.a1, reason="targeted_reset")
        self.assertIsNone(self.machine.staged(attempt.token, self.a1))
        self.assertIsNotNone(self.machine.staged(attempt.token, self.a2))
        receipt = self.machine.accept_attempt(attempt.token)
        self.assertEqual(receipt.committed_keys, (self.a2,))
        self.assertIsNone(self.machine.committed(self.a1))

    def test_snapshot_roundtrip_keeps_only_committed_state_and_rejects_tamper(self) -> None:
        first = self.machine.begin_attempt(step=1, increment=1)
        self.machine.evaluate(first.token, self.a1, lambda base: (2.0, 3.0))
        self.machine.accept_attempt(first.token)
        open_attempt = self.machine.begin_attempt(step=1, increment=2)
        self.machine.evaluate(open_attempt.token, self.a1, lambda base: (100.0, 200.0))
        self.machine.evaluate(open_attempt.token, self.a2, lambda base: (300.0, 400.0))
        with self.assertRaises(InvalidTransitionError):
            self.machine.snapshot()
        self.machine.abandon_attempt(open_attempt.token, reason="job_restart")
        snapshot = self.machine.snapshot()
        self.assertEqual(len(snapshot["sha256"]), 64)

        restored = ReferenceStateMachine.restore(snapshot, expected_fingerprint="gru-test-fingerprint")
        self.assertIsNone(restored.active_attempt)
        self.assertEqual(restored.accepted_generation, 1)
        self.assertEqual(restored.committed(self.a1).payload, (2.0, 3.0))
        self.assertIsNone(restored.committed(self.a2))
        next_attempt = restored.begin_attempt(step=1, increment=2)
        self.assertEqual(next_attempt.token, open_attempt.token + 1)
        seen: list[tuple[float, ...]] = []
        restored.evaluate(next_attempt.token, self.a1, lambda base: seen.append(base) or (5.0, 6.0))
        self.assertEqual(seen, [(2.0, 3.0)])
        restored.accept_attempt(next_attempt.token)
        self.assertEqual(restored.committed(self.a1).payload, (5.0, 6.0))
        # Original object and snapshot are independent.
        self.assertEqual(self.machine.committed(self.a1).payload, (2.0, 3.0))

        tampered = copy.deepcopy(snapshot)
        tampered["payload"]["committed"][0]["payload"][0] = 999.0
        with self.assertRaises(SnapshotError):
            ReferenceStateMachine.restore(tampered, expected_fingerprint="gru-test-fingerprint")
        with self.assertRaises(SnapshotError):
            ReferenceStateMachine.restore(snapshot, expected_fingerprint="different-model")
        with self.assertRaises(SnapshotError):
            ReferenceStateMachine.restore({"sha256": "bad"}, expected_fingerprint="gru-test-fingerprint")

    def test_empty_payload_supports_stateless_sparse_predictor_records(self) -> None:
        machine = ReferenceStateMachine("sparse-mlp-fingerprint", ())
        key = StateKey("trajectory-S", 17, 4)
        attempt = machine.begin_attempt(step=1, increment=1)
        receipt = machine.evaluate(attempt.token, key, lambda base: ())
        self.assertTrue(receipt.valid)
        machine.accept_attempt(attempt.token, required_keys=[key])
        self.assertEqual(machine.committed(key).payload, ())

    def test_invalid_key_arguments_are_rejected(self) -> None:
        for args in (("", 1, 1), ("t", 0, 1), ("t", 1, 0)):
            with self.assertRaises(ValueError):
                StateKey(*args)
        with self.assertRaises(ValueError):
            ReferenceStateMachine("", (0.0,))
        with self.assertRaises(ValueError):
            ReferenceStateMachine("model", (float("inf"),))


if __name__ == "__main__":
    unittest.main(verbosity=2)

