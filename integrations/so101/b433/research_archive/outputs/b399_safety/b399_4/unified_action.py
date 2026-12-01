"""B399.4: strictly offline unified action safety prototype.

This module has no robot, motor bus or ROS imports.
It must not be used for hardware dispatch.
"""

from dataclasses import dataclass
import numpy as np


JOINT_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

JOINT_UNITS = (
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "normalized_0_100",
)


class SafetyReject(RuntimeError):
    pass


@dataclass(frozen=True)
class ActionSchema:
    names: tuple
    units: tuple
    semantic: str = "absolute_position"


@dataclass(frozen=True)
class SafetyEnvelope:
    lower: tuple
    upper: tuple
    max_step: tuple
    mode: str = "OFFLINE_TEST_ONLY"


class UnifiedActionAdapter:

    def __init__(self, envelope):

        if envelope.mode != "OFFLINE_TEST_ONLY":
            raise SafetyReject("HARDWARE_MODE_FORBIDDEN")

        self.envelope = envelope

        self.lower = self._vector(envelope.lower)
        self.upper = self._vector(envelope.upper)
        self.max_step = self._vector(envelope.max_step)

        if not np.all(self.lower < self.upper):
            raise SafetyReject("INVALID_LIMITS")

        if not np.all(self.max_step > 0):
            raise SafetyReject("INVALID_STEP_LIMITS")

        self.latched = False
        self.reason = None
        self.policy = None
        self.current_state = None

    @staticmethod
    def _vector(value):

        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "fi":
                raise SafetyReject("INVALID_DTYPE")

        try:
            x = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise SafetyReject("INVALID_VALUE")

        if x.shape != (6,):
            raise SafetyReject("INVALID_SHAPE")

        if not np.isfinite(x).all():
            raise SafetyReject("NONFINITE")

        return x.copy()

    @staticmethod
    def _check_schema(schema):

        if not isinstance(schema, ActionSchema):
            raise SafetyReject("INVALID_SCHEMA")

        if tuple(schema.names) != JOINT_NAMES:
            raise SafetyReject("JOINT_ORDER_MISMATCH")

        if tuple(schema.units) != JOINT_UNITS:
            raise SafetyReject("UNIT_MISMATCH")

        if schema.semantic != "absolute_position":
            raise SafetyReject("SEMANTIC_MISMATCH")

    def _latch(self, reason):

        self.latched = True
        self.reason = str(reason)
        self.current_state = None
        raise SafetyReject(self.reason)

    def reset(self):

        # Only resets the offline prototype.
        # Does not authorize hardware or restore previous state.
        self.latched = False
        self.reason = None
        self.policy = None
        self.current_state = None

    def initialize(self, policy, state, schema):

        if self.latched:
            raise SafetyReject(
                f"LATCHED:{self.reason}"
            )

        try:
            if policy not in ("ACT", "SMOLVLA"):
                raise SafetyReject("UNKNOWN_POLICY")

            self._check_schema(schema)
            state = self._vector(state)

            if np.any(state < self.lower):
                raise SafetyReject("STATE_LOWER_LIMIT")

            if np.any(state > self.upper):
                raise SafetyReject("STATE_UPPER_LIMIT")

            self.policy = policy
            self.current_state = state

        except SafetyReject as e:
            self._latch(e)

    def validate(self, policy, action, schema):

        if self.latched:
            raise SafetyReject(
                f"LATCHED:{self.reason}"
            )

        try:
            if self.current_state is None:
                raise SafetyReject("STATE_NOT_INITIALIZED")

            if policy != self.policy:
                raise SafetyReject("POLICY_SWITCH_REQUIRES_RESET")

            self._check_schema(schema)
            action = self._vector(action)

            if np.any(action < self.lower):
                raise SafetyReject("JOINT_LOWER_LIMIT")

            if np.any(action > self.upper):
                raise SafetyReject("JOINT_UPPER_LIMIT")

            delta = np.abs(
                action - self.current_state
            )

            if np.any(delta > self.max_step):
                raise SafetyReject("STEP_LIMIT")

            # Deliberately do not advance current_state.
            # A validated command is not a measured robot state.
            return action.copy()

        except SafetyReject as e:
            self._latch(e)

    def update_measured_state(self, state):

        if self.latched:
            raise SafetyReject(
                f"LATCHED:{self.reason}"
            )

        try:
            if self.current_state is None:
                raise SafetyReject("STATE_NOT_INITIALIZED")

            state = self._vector(state)

            if np.any(state < self.lower):
                raise SafetyReject("STATE_LOWER_LIMIT")

            if np.any(state > self.upper):
                raise SafetyReject("STATE_UPPER_LIMIT")

            self.current_state = state

        except SafetyReject as e:
            self._latch(e)
