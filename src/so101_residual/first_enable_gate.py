"""Offline SO101 first-enable safety gate.

This module never connects hardware or enables motor torque.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from math import isfinite
from time import monotonic
from typing import Mapping


class State(Enum):
    BLOCKED = auto()
    POSITION_VALIDATED = auto()
    TARGET_SYNCED = auto()
    SYNC_VERIFIED = auto()


@dataclass
class FirstEnableGate:
    expected_joints: tuple[str, ...]
    joint_limits: Mapping[str, tuple[float, float]]
    max_feedback_age_s: float = 0.2
    state: State = State.BLOCKED
    _positions: dict = field(default_factory=dict, init=False)
    _target: dict = field(default_factory=dict, init=False)
    _observed_at: float | None = field(default=None, init=False)

    def __post_init__(self):
        if not self.expected_joints:
            raise ValueError("Expected joints cannot be empty")

        if len(set(self.expected_joints)) != len(self.expected_joints):
            raise ValueError("Duplicate joints")

        if set(self.joint_limits) != set(self.expected_joints):
            raise ValueError("Joint limits mismatch")

        for low, high in self.joint_limits.values():
            if not (
                isfinite(low)
                and isfinite(high)
                and low < high
            ):
                raise ValueError("Invalid joint limits")

        if not isfinite(self.max_feedback_age_s) or self.max_feedback_age_s <= 0:
            raise ValueError("Invalid feedback timeout")

    def reset(self):
        self.state = State.BLOCKED
        self._positions.clear()
        self._target.clear()
        self._observed_at = None

    def _check_positions(self, positions):
        if set(positions) != set(self.expected_joints):
            raise ValueError("Joint set mismatch")

        for joint, value in positions.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"Invalid position: {joint}")

            low, high = self.joint_limits[joint]

            if not low <= value <= high:
                raise ValueError(f"Joint outside limits: {joint}")

    def _check_freshness(self):
        if self._observed_at is None:
            raise RuntimeError("No position observation")

        age = monotonic() - self._observed_at

        if age < 0:
            self.reset()
            raise RuntimeError("Feedback timestamp is in the future")

        if age > self.max_feedback_age_s:
            self.reset()
            raise RuntimeError("Stale position feedback")

    def _validate_sample_time(self, observed_at: float) -> float:
        if (
            isinstance(observed_at, bool)
            or not isinstance(observed_at, (int, float))
            or not isfinite(observed_at)
        ):
            raise ValueError("Invalid feedback timestamp")

        observed_at = float(observed_at)
        age = monotonic() - observed_at

        if age < 0:
            raise ValueError("Feedback timestamp is in the future")

        if age > self.max_feedback_age_s:
            self.reset()
            raise RuntimeError("Stale position feedback")

        return observed_at

    def validate_positions(self, positions, *, observed_at: float):
        self.reset()
        self._check_positions(positions)

        sample_time = self._validate_sample_time(observed_at)

        self._positions = dict(positions)
        self._observed_at = sample_time
        self.state = State.POSITION_VALIDATED

    def sync_target(self, target):
        if self.state != State.POSITION_VALIDATED:
            raise RuntimeError("Positions not validated")

        self._check_freshness()

        try:
            self._check_positions(target)

            if any(
                target[j] != self._positions[j]
                for j in self.expected_joints
            ):
                raise RuntimeError("Target differs from actual position")
        except Exception:
            self.reset()
            raise

        self._target = dict(target)
        self.state = State.TARGET_SYNCED

    def verify_sync(self, feedback, *, observed_at: float):
        if self.state != State.TARGET_SYNCED:
            raise RuntimeError("Target not synchronized")

        self._check_freshness()

        try:
            self._check_positions(feedback)

            sample_time = self._validate_sample_time(observed_at)

            if any(
                feedback[j] != self._target[j]
                for j in self.expected_joints
            ):
                raise RuntimeError("Sync verification failed")

        except Exception:
            self.reset()
            raise

        # Record the timestamp of the newly verified feedback.
        self._observed_at = sample_time
        self.state = State.SYNC_VERIFIED

    def ready_for_review(self):
        if self.state != State.SYNC_VERIFIED:
            return False

        try:
            self._check_freshness()
        except RuntimeError:
            return False

        return True
