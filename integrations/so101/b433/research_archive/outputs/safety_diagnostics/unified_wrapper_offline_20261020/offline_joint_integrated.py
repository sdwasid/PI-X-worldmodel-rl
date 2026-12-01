
"""Offline-only joint and telemetry safety composition.

No hardware driver imports or real robot connections.
The joint validator is injectable; production integration is NOT authorized.
"""

from offline_unified_wrapper import (
    SafetyStop,
    UnifiedSafetyWrapper,
)


class OfflineJointIntegratedWrapper:
    def __init__(self, robot, limits=None, joint_validator=None):
        self._safety = UnifiedSafetyWrapper(robot, limits)
        self._joint_validator = joint_validator

    @property
    def fault_latched(self):
        return self._safety.fault_latched

    def send_action(self, action):
        safety = self._safety

        with safety._lock:
            if safety.fault_latched:
                raise SafetyStop(
                    f"FAULT_LATCHED:{safety.fault_reason}"
                )

            # 缺失真实关节校验器时，必须拒绝动作。
            validator = self._joint_validator

            if validator is None or not callable(
                getattr(validator, "validate", None)
            ):
                safety._stop("JOINT_GUARD_UNAVAILABLE")

            try:
                validator.validate(action)
            except Exception as exc:
                safety._stop(
                    f"JOINT_GUARD_REJECTED:{type(exc).__name__}"
                )

        # 原统一 Wrapper 负责遥测、Status65、阈值和发送。
        # 本离线适配器不作为并发安全或真机集成证明。
        return safety.send_action(action)

    def send_action_checked(self, action):
        return self.send_action(action)
