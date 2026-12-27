"""Executable S02 semantics for accepted, rejected, cut-back, and reset calls.

This is a serializable reference model, not the production Fortran
implementation.  It deliberately uses sparse dictionaries keyed by
``(trajectory_id, element_id, integration_point_id)`` so there is no
rectangular element/IP ceiling.  The rules implemented here are the contract
that the S03 online ledger must preserve.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping, Sequence


class StateMachineError(RuntimeError):
    """Base class for rejected lifecycle operations."""


class InvalidTransitionError(StateMachineError):
    """The event is illegal in the current lifecycle state."""


class MissingPredictionError(StateMachineError):
    """An accepted increment is missing one or more required staged keys."""


class QuarantinedKeyError(StateMachineError):
    """A key needs an explicit reset before another neural prediction."""


class SnapshotError(StateMachineError):
    """A restart snapshot is malformed, corrupt, or incompatible."""


@dataclass(frozen=True, order=True)
class StateKey:
    """Globally unique sparse key; IDs may be arbitrary positive integers."""

    trajectory_id: str
    element_id: int
    integration_point_id: int

    def __post_init__(self) -> None:
        if not self.trajectory_id:
            raise ValueError("trajectory_id must be nonempty")
        if self.element_id < 1:
            raise ValueError("element_id must be positive")
        if self.integration_point_id < 1:
            raise ValueError("integration_point_id must be positive")


@dataclass(frozen=True)
class Attempt:
    token: int
    step: int
    increment: int
    label: str = ""

    def __post_init__(self) -> None:
        if self.token < 1 or self.step < 1 or self.increment < 1:
            raise ValueError("attempt token, step, and increment must be positive")


@dataclass(frozen=True)
class Epoch:
    step: int
    increment: int
    attempt_token: int
    accepted_generation: int


@dataclass(frozen=True)
class CommittedRecord:
    payload: tuple[float, ...]
    epoch: Epoch


@dataclass(frozen=True)
class StagedRecord:
    key: StateKey
    attempt_token: int
    revision: int
    valid: bool
    payload: tuple[float, ...] | None
    base_accepted_generation: int
    reason: str = ""


@dataclass(frozen=True)
class EvaluationReceipt:
    key: StateKey
    attempt_token: int
    revision: int
    valid: bool
    reason: str
    base_accepted_generation: int


@dataclass(frozen=True)
class CommitReceipt:
    attempt_token: int
    accepted_generation: int
    committed_keys: tuple[StateKey, ...]
    quarantined_keys: tuple[StateKey, ...]


def _tuple_payload(values: Iterable[float], dimension: int) -> tuple[float, ...]:
    payload = tuple(float(value) for value in values)
    if len(payload) != dimension:
        raise ValueError(f"payload has length {len(payload)}, expected {dimension}")
    if not all(math.isfinite(value) for value in payload):
        raise ValueError("payload contains NaN or infinity")
    return payload


class ReferenceStateMachine:
    """One serialized state stream with immutable committed history.

    ``initial_payload`` is the hidden state before the first accepted
    observation, normally all zeros.  Every attempt gets a monotonically
    increasing token.  A call always reads committed state from *before* the
    attempt and only writes a separately stored candidate.  Acceptance is the
    sole operation that can publish candidates.
    """

    SNAPSHOT_FORMAT = "polycrystal_s02_restart_snapshot_v1"

    def __init__(self, model_fingerprint: str, initial_payload: Sequence[float]) -> None:
        if not model_fingerprint:
            raise ValueError("model_fingerprint must be nonempty")
        raw = tuple(float(value) for value in initial_payload)
        if not all(math.isfinite(value) for value in raw):
            raise ValueError("initial payload must be finite")
        self.model_fingerprint = model_fingerprint
        self.initial_payload = raw
        self._dimension = len(raw)
        self._committed: dict[StateKey, CommittedRecord] = {}
        self._quarantined: set[StateKey] = set()
        self._staged: dict[int, dict[StateKey, StagedRecord]] = {}
        self._closed_tokens: set[int] = set()
        self._active: Attempt | None = None
        self._next_token = 1
        self._accepted_generation = 0
        self._reset_count = 0
        self._event_sequence = 0
        self._events: list[dict[str, object]] = []
        self._metrics = {
            "calls_total": 0,
            "valid_staged": 0,
            "invalid_staged": 0,
            "staged_replacements": 0,
            "attempts_started": 0,
            "attempts_accepted": 0,
            "attempts_abandoned": 0,
            "keys_committed_total": 0,
            "keys_quarantined_total": 0,
            "key_resets": 0,
            "global_resets": 0,
        }
        self._lock = threading.RLock()

    def _event(self, event: str, **fields: object) -> None:
        self._event_sequence += 1
        self._events.append({"sequence": self._event_sequence, "event": event, **fields})

    @property
    def active_attempt(self) -> Attempt | None:
        return self._active

    @property
    def accepted_generation(self) -> int:
        return self._accepted_generation

    def committed(self, key: StateKey) -> CommittedRecord | None:
        """Return immutable committed history, or ``None`` before first commit."""

        with self._lock:
            if key in self._quarantined:
                raise QuarantinedKeyError(f"{key} is quarantined until reset")
            return self._committed.get(key)

    def staged(self, token: int, key: StateKey) -> StagedRecord | None:
        with self._lock:
            return self._staged.get(token, {}).get(key)

    def quarantined_keys(self) -> tuple[StateKey, ...]:
        with self._lock:
            return tuple(sorted(self._quarantined))

    def events(self) -> list[dict[str, object]]:
        with self._lock:
            return [dict(item) for item in self._events]

    def metrics(self) -> dict[str, int]:
        with self._lock:
            result = dict(self._metrics)
            result.update(
                {
                    "committed_key_count": len(self._committed),
                    "quarantined_key_count": len(self._quarantined),
                    "open_staged_key_count": len(self._staged.get(self._active.token, {})) if self._active else 0,
                    "accepted_generation": self._accepted_generation,
                }
            )
            return result

    def begin_attempt(self, *, step: int, increment: int, label: str = "") -> Attempt:
        """Open one physical increment attempt (including later cutbacks)."""

        with self._lock:
            if self._active is not None:
                raise InvalidTransitionError(
                    f"attempt {self._active.token} is still open; accept or abandon it first"
                )
            attempt = Attempt(self._next_token, int(step), int(increment), label)
            self._next_token += 1
            self._active = attempt
            self._staged[attempt.token] = {}
            self._metrics["attempts_started"] += 1
            self._event("attempt_started", token=attempt.token, step=attempt.step, increment=attempt.increment, label=label)
            return attempt

    def _require_active(self, token: int) -> Attempt:
        if self._active is None:
            raise InvalidTransitionError("no attempt is open")
        if self._active.token != token:
            state = "closed" if token in self._closed_tokens or token < self._next_token else "unknown"
            raise InvalidTransitionError(f"attempt token {token} is not active ({state})")
        return self._active

    def _base(self, key: StateKey) -> tuple[tuple[float, ...], int]:
        record = self._committed.get(key)
        if record is None:
            return self.initial_payload, 0
        return record.payload, record.epoch.accepted_generation

    def _stage(
        self,
        attempt: Attempt,
        key: StateKey,
        *,
        valid: bool,
        payload: tuple[float, ...] | None,
        reason: str,
    ) -> StagedRecord:
        bucket = self._staged[attempt.token]
        previous = bucket.get(key)
        revision = 1 if previous is None else previous.revision + 1
        if previous is not None:
            self._metrics["staged_replacements"] += 1
        base_generation_int = self._base_generation(key)
        record = StagedRecord(
            key=key,
            attempt_token=attempt.token,
            revision=revision,
            valid=valid,
            payload=payload,
            base_accepted_generation=base_generation_int,
            reason=reason,
        )
        bucket[key] = record
        self._metrics["valid_staged" if valid else "invalid_staged"] += 1
        self._event(
            "prediction_staged",
            token=attempt.token,
            key=asdict(key),
            revision=revision,
            valid=valid,
            reason=reason,
        )
        return record

    def _base_generation(self, key: StateKey) -> int:
        record = self._committed.get(key)
        return 0 if record is None else record.epoch.accepted_generation

    def evaluate(
        self,
        token: int,
        key: StateKey,
        compute: Callable[[tuple[float, ...]], Sequence[float]],
    ) -> EvaluationReceipt:
        """Evaluate candidate hidden state from committed base.

        A callback exception or invalid output is recorded as an invalid
        evaluation for this revision.  It replaces an earlier valid candidate
        of the same key/token, because the accepted increment must reflect its
        latest call.  The callback receives the old committed payload only.
        """

        with self._lock:
            attempt = self._require_active(token)
            if key in self._quarantined:
                raise QuarantinedKeyError(f"{key} is quarantined until explicit reset")
            self._metrics["calls_total"] += 1
            base, _ = self._base(key)
            try:
                candidate_raw = compute(base)
                candidate = _tuple_payload(candidate_raw, self._dimension)
            except Exception as error:  # callback failure is an invalid prediction, not a state commit
                reason = f"{type(error).__name__}: {error}"
                record = self._stage(attempt, key, valid=False, payload=None, reason=reason)
            else:
                record = self._stage(attempt, key, valid=True, payload=candidate, reason="")
            return EvaluationReceipt(
                key=key,
                attempt_token=token,
                revision=record.revision,
                valid=record.valid,
                reason=record.reason,
                base_accepted_generation=record.base_accepted_generation,
            )

    def stage_invalid(self, token: int, key: StateKey, reason: str) -> EvaluationReceipt:
        """Record that a call was evaluated but produced no usable payload."""

        with self._lock:
            attempt = self._require_active(token)
            if key in self._quarantined:
                raise QuarantinedKeyError(f"{key} is quarantined until explicit reset")
            if not reason:
                reason = "invalid prediction"
            self._metrics["calls_total"] += 1
            record = self._stage(attempt, key, valid=False, payload=None, reason=reason)
            return EvaluationReceipt(
                key=key,
                attempt_token=token,
                revision=record.revision,
                valid=False,
                reason=reason,
                base_accepted_generation=record.base_accepted_generation,
            )

    def abandon_attempt(self, token: int, *, reason: str) -> None:
        """Roll back an equilibrium iteration or cut-back attempt completely."""

        with self._lock:
            attempt = self._require_active(token)
            if not reason:
                raise ValueError("an abandonment reason is required")
            discarded = len(self._staged[attempt.token])
            del self._staged[attempt.token]
            self._active = None
            self._closed_tokens.add(token)
            self._metrics["attempts_abandoned"] += 1
            self._event("attempt_abandoned", token=token, reason=reason, discarded_staged_keys=discarded)

    def accept_attempt(self, token: int, *, required_keys: Iterable[StateKey] = ()) -> CommitReceipt:
        """Publish latest valid candidates for the accepted increment atomically.

        Missing required keys raise before any state changes.  A latest
        invalid evaluation is never published; its key is quarantined while
        the previously committed payload remains available for forensics and
        restart auditing.  Other valid keys in the same accepted increment do
        commit, allowing the hybrid solver to continue classically for the
        quarantined key only.
        """

        with self._lock:
            attempt = self._require_active(token)
            bucket = self._staged[attempt.token]
            required = set(required_keys)
            missing = sorted(required.difference(bucket))
            if missing:
                raise MissingPredictionError(f"accepted attempt is missing required staged keys: {missing}")
            self._accepted_generation += 1
            epoch = Epoch(attempt.step, attempt.increment, attempt.token, self._accepted_generation)
            committed_keys: list[StateKey] = []
            quarantined: list[StateKey] = []
            for key in sorted(bucket):
                stage = bucket[key]
                if stage.valid:
                    assert stage.payload is not None
                    self._committed[key] = CommittedRecord(stage.payload, epoch)
                    committed_keys.append(key)
                else:
                    self._quarantined.add(key)
                    quarantined.append(key)
            del self._staged[attempt.token]
            self._active = None
            self._closed_tokens.add(token)
            self._metrics["attempts_accepted"] += 1
            self._metrics["keys_committed_total"] += len(committed_keys)
            self._metrics["keys_quarantined_total"] += len(quarantined)
            self._event(
                "attempt_accepted",
                token=token,
                accepted_generation=epoch.accepted_generation,
                committed_keys=[asdict(key) for key in committed_keys],
                quarantined_keys=[asdict(key) for key in quarantined],
            )
            return CommitReceipt(token, epoch.accepted_generation, tuple(committed_keys), tuple(quarantined))

    def reset_key(self, key: StateKey, *, reason: str) -> None:
        """Forget one key and invalidate any candidate staged in an open attempt."""

        with self._lock:
            if not reason:
                raise ValueError("a reset reason is required")
            self._committed.pop(key, None)
            self._quarantined.discard(key)
            if self._active is not None:
                self._staged[self._active.token].pop(key, None)
            self._reset_count += 1
            self._metrics["key_resets"] += 1
            self._event("key_reset", key=asdict(key), reason=reason, reset_count=self._reset_count)

    def reset_all(self, *, reason: str) -> None:
        """Invalidate run state, candidates, and the active token together."""

        with self._lock:
            if not reason:
                raise ValueError("a reset reason is required")
            old_token = None if self._active is None else self._active.token
            if old_token is not None:
                self._closed_tokens.add(old_token)
            self._committed.clear()
            self._quarantined.clear()
            self._staged.clear()
            self._active = None
            self._accepted_generation = 0
            self._reset_count += 1
            self._metrics["global_resets"] += 1
            self._event("global_reset", reason=reason, invalidated_attempt_token=old_token, reset_count=self._reset_count)

    def snapshot(self) -> dict[str, object]:
        """Return a checksummed restart snapshot; open attempts are rejected."""

        with self._lock:
            if self._active is not None:
                raise InvalidTransitionError(
                    "abandon or accept the open attempt before exporting a restart snapshot"
                )
            records: list[dict[str, object]] = []
            for key in sorted(self._committed):
                record = self._committed[key]
                records.append(
                    {
                        "key": asdict(key),
                        "payload": list(record.payload),
                        "epoch": asdict(record.epoch),
                    }
                )
            core: dict[str, object] = {
                "format": self.SNAPSHOT_FORMAT,
                "model_fingerprint": self.model_fingerprint,
                "initial_payload": list(self.initial_payload),
                "accepted_generation": self._accepted_generation,
                "next_attempt_token": self._next_token,
                "committed": records,
                "quarantined": [asdict(key) for key in sorted(self._quarantined)],
            }
            canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            return {"payload": core, "sha256": hashlib.sha256(canonical).hexdigest()}

    @classmethod
    def restore(cls, snapshot: Mapping[str, object], *, expected_fingerprint: str) -> "ReferenceStateMachine":
        """Restore committed state only; any pre-restart trial is absent."""

        try:
            core = snapshot["payload"]
            supplied_digest = str(snapshot["sha256"])
            if not isinstance(core, Mapping):
                raise TypeError("snapshot payload is not a mapping")
            canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            actual_digest = hashlib.sha256(canonical).hexdigest()
            if not hmac.compare_digest(actual_digest, supplied_digest):
                raise SnapshotError("restart snapshot checksum mismatch")
            if core["format"] != cls.SNAPSHOT_FORMAT:
                raise SnapshotError("unsupported restart snapshot format")
            if core["model_fingerprint"] != expected_fingerprint:
                raise SnapshotError("model fingerprint does not match restart snapshot")
            initial = tuple(float(value) for value in core["initial_payload"])
            machine = cls(expected_fingerprint, initial)
            machine._accepted_generation = int(core["accepted_generation"])
            machine._next_token = int(core["next_attempt_token"])
            for raw_record in core["committed"]:
                raw_key = raw_record["key"]
                key = StateKey(str(raw_key["trajectory_id"]), int(raw_key["element_id"]), int(raw_key["integration_point_id"]))
                payload = _tuple_payload(raw_record["payload"], machine._dimension)
                raw_epoch = raw_record["epoch"]
                epoch = Epoch(
                    int(raw_epoch["step"]),
                    int(raw_epoch["increment"]),
                    int(raw_epoch["attempt_token"]),
                    int(raw_epoch["accepted_generation"]),
                )
                machine._committed[key] = CommittedRecord(payload, epoch)
            for raw_key in core["quarantined"]:
                machine._quarantined.add(
                    StateKey(str(raw_key["trajectory_id"]), int(raw_key["element_id"]), int(raw_key["integration_point_id"]))
                )
            machine._event("restored", accepted_generation=machine._accepted_generation)
            return machine
        except SnapshotError:
            raise
        except Exception as error:
            raise SnapshotError(f"cannot restore restart snapshot: {error}") from error

