
"""Offline-only atomic safety wrapper.

Uses actual JointLimitGuard algorithm extracted from local LeRobot.
Only built-in MemoryRobot is accepted.
No hardware connection or motor control.
"""

import ast
import math
from pathlib import Path

from offline_unified_wrapper import (
    UnifiedSafetyWrapper,
    SafetyStop,
    MemoryRobot,
)


def load_real_joint_guard(source_path):
    """Extract actual class methods without executing hardware packages."""

    tree = ast.parse(
        Path(source_path).read_text(encoding="utf-8")
    )

    selected = []
    found = set()

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                node.targets if isinstance(node, ast.Assign)
                else [node.target]
            )

            if any(
                isinstance(t, ast.Name) and t.id == "JOINTS"
                for t in targets
            ):
                # Only literal joint definitions are permitted.
                ast.literal_eval(node.value)
                selected.append(node)
                found.add("JOINTS")

        if isinstance(node, ast.ClassDef):
            if node.name in ("JointLimitError", "JointLimitGuard"):
                selected.append(node)
                found.add(node.name)

    required = {"JOINTS", "JointLimitError", "JointLimitGuard"}

    if found != required:
        raise RuntimeError(
            f"REAL_JOINT_GUARD_INCOMPLETE: {required - found}"
        )

    module = ast.fix_missing_locations(
        ast.Module(body=selected, type_ignores=[])
    )

    scope = {"math": math}

    exec(
        compile(module, str(source_path), "exec"),
        scope,
    )

    return scope["JointLimitGuard"]


class AtomicOfflineWrapper(UnifiedSafetyWrapper):
    """One lock protects every simulated dispatch stage."""

    def __init__(self, robot, limits, joint_guard):
        super().__init__(robot, limits)

        if type(robot) is not MemoryRobot:
            raise TypeError("Only MemoryRobot is permitted")

        if joint_guard is None or not callable(
            getattr(joint_guard, "validate", None)
        ):
            raise TypeError("Actual joint validator is required")

        self._joint_guard = joint_guard

    def send_action(self, action):
        with self._lock:

            if self.fault_latched:
                raise SafetyStop(
                    f"FAULT_LATCHED:{self.fault_reason}"
                )

            # Stage 1: actual LeRobot joint-limit algorithm.
            try:
                self._joint_guard.validate(action)
            except Exception as exc:
                self._stop(
                    f"JOINT_LIMIT_FAILED:{type(exc).__name__}"
                )

            # Stage 2: hardware limits must exist.
            limits = self._check_limits()

            # Stage 3: read simulated telemetry.
            try:
                telemetry = self._robot.read_telemetry()
            except Exception as exc:
                self._stop(
                    f"TELEMETRY_READ_FAILED:{type(exc).__name__}"
                )

            # Stage 4: telemetry and Status65.
            self._check_telemetry(telemetry, limits)

            # Stage 5: reject malformed actions.
            if type(action) is not dict or not action:
                self._stop("INVALID_ACTION")

            for key, value in action.items():
                if (
                    type(key) is not str
                    or type(value) not in (int, float)
                    or not math.isfinite(value)
                ):
                    self._stop("INVALID_ACTION")

            # Stage 6: sole simulated dispatch point,
            # still under the same lock.
            try:
                return self._robot.send_action(action)
            except Exception as exc:
                self._stop(
                    f"DISPATCH_FAILED:{type(exc).__name__}"
                )

    def send_action_checked(self, action):
        return self.send_action(action)
