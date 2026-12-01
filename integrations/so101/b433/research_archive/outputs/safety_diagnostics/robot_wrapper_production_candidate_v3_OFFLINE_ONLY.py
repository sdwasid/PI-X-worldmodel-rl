# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Thread-safe robot wrapper for concurrent observation/action access."""

from __future__ import annotations

from threading import Lock
from typing import Any

from lerobot.robots import Robot


class ThreadSafeRobot:
    """Lock-protected wrapper around a :class:`Robot` for use with background threads.

    When RTC inference runs in a background thread while the main loop
    executes actions, both threads may access the robot concurrently.
    This wrapper serialises ``get_observation`` and ``send_action`` calls.

    Read-only properties are proxied without the lock since they don't
    mutate hardware state.
    """

    def __init__(self, robot: Robot) -> None:
        self._robot = robot
        self._lock = Lock()

    # -- Lock-protected I/O --------------------------------------------------

    def get_observation(self) -> dict[str, Any]:
        with self._lock:
            return self._robot.get_observation()


    def _validate_joint_limits_locked(self, action):
        """Validate SO101 follower joint targets under the existing lock."""
        from dataclasses import asdict, is_dataclass

        from lerobot.rollout.joint_limit_guard import JointLimitGuard

        robot = self._robot

        if getattr(robot, "robot_type", None) not in {"so100_follower", "so101_follower"}:
            return

        config = getattr(robot, "config", None)

        if config is None or getattr(config, "use_degrees", None) is not True:
            raise RuntimeError(
                "SO101 joint guard requires degree mode"
            )

        calibration = getattr(robot, "calibration", None)

        if not isinstance(calibration, dict):
            raise RuntimeError(
                "SO101 calibration unavailable"
            )

        calibration_dict = {}

        for joint in (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
        ):
            if joint not in calibration:
                raise RuntimeError(
                    f"Missing SO101 calibration: {joint}"
                )

            item = calibration[joint]

            if is_dataclass(item) and not isinstance(item, type):
                calibration_dict[joint] = asdict(item)
            elif isinstance(item, dict):
                calibration_dict[joint] = item.copy()
            else:
                raise RuntimeError(
                    f"Invalid calibration object: {joint}"
                )

        guard = JointLimitGuard(calibration_dict)

        guard.validate(action)



    def send_action(self, action):
        """HX-30HM V3 offline candidate; NEVER use for real hardware."""
        import math

        with self._lock:

            def trip(reason):
                self._hx30hm_fault_latched = True
                self._hx30hm_fault_reason = reason
                raise RuntimeError(reason)

            # 统一检查新旧故障锁存。
            if getattr(self, "_hx30hm_fault_latched", False):
                raise RuntimeError("HX30HM_FAULT_LATCHED")

            old_guard = getattr(
                self, "_gripper_safety_guard", None
            )

            if (
                old_guard is not None
                and getattr(old_guard, "fault_latched", False)
            ):
                trip("LEGACY_GRIPPER_FAULT_LATCHED")

            robot = self._robot

            if getattr(robot, "robot_type", None) != "so101_follower":
                trip("UNSUPPORTED_ROBOT")

            # 保留真实关节限位算法。
            # 普通关节越界只拒绝本次动作，不视为硬件故障。
            try:
                self._validate_joint_limits_locked(action)
            except Exception as exc:
                if type(exc).__name__ == "JointLimitError":
                    raise
                trip("JOINT_GUARD_UNAVAILABLE_OR_FAILED")

            # V3 只允许内存模拟对象进入后续发送路径。
            # 这不是硬件身份认证，不能作为生产安全边界。
            if type(robot).__name__ != "_HX30HMOfflineMockRobot":
                trip("HARDWARE_DEPLOYMENT_NOT_AUTHORIZED")

            limits = getattr(
                self, "_hx30hm_approved_limits", None
            )

            required = (
                "max_load",
                "max_current",
                "max_temperature",
                "min_voltage",
                "max_voltage",
            )

            if not isinstance(limits, dict):
                trip("HARDWARE_LIMITS_UNAVAILABLE")

            if any(key not in limits for key in required):
                trip("HARDWARE_LIMITS_INCOMPLETE")

            for key in required:
                value = limits[key]

                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    trip("INVALID_HARDWARE_LIMIT")

            # Limits use engineering units: load signed steps, current mA,
            # temperature deg C, voltage V. Manufacturer range is NOT
            # an approved operational threshold.
            if (
                not 9.0 <= limits["min_voltage"] < limits["max_voltage"] <= 12.6
                or limits["max_load"] > 1023
                or limits["max_current"] > 6000
                or limits["max_temperature"] > 100
            ):
                trip("INVALID_HARDWARE_LIMIT")

            bus = getattr(robot, "bus", None)

            if bus is None:
                trip("MOTOR_BUS_UNAVAILABLE")

            try:
                readings = {
                    "load": bus.read(
                        "Present_Load",
                        "gripper",
                        normalize=False
                    ),
                    "current": bus.read(
                        "Present_Current",
                        "gripper",
                        normalize=False
                    ),
                    "temperature": bus.read(
                        "Present_Temperature",
                        "gripper",
                        normalize=False
                    ),
                    "voltage": bus.read(
                        "Present_Voltage",
                        "gripper",
                        normalize=False
                    ),
                    "status": bus.read(
                        "Status",
                        "gripper",
                        normalize=False
                    ),
                }
            except Exception as exc:
                trip("TELEMETRY_READ_FAILED:" + type(exc).__name__)

            for key, value in readings.items():
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                ):
                    trip("INVALID_TELEMETRY:" + key)

            # bus.read(normalize=False) returns sign-decoded load,
            # but raw current in mA and voltage in decivolts.
            # Reject values outside the representable register bounds.
            for key, lower, upper in (
                ("load", -1023, 1023),
                ("current", 0, 65535),
                ("temperature", 0, 100),
                ("voltage", 0, 255),
                ("status", 0, 255),
            ):
                val = readings[key]
                if type(val) is not int or not lower <= val <= upper:
                    trip("INVALID_TELEMETRY:" + key)

            status = readings["status"]
            voltage_v = readings["voltage"] / 10.0

            # Status65 六类已知故障及未知位：
            # 任何非零值均拒绝动作并锁存。
            if status != 0:
                trip("HX30HM_STATUS65_FAULT:" + str(status))

            if (
                abs(readings["load"]) > limits["max_load"]
                or readings["current"] < 0
                or readings["current"] > limits["max_current"]
                or readings["temperature"] < 0
                or readings["temperature"] > limits["max_temperature"]
                or not (
                    limits["min_voltage"]
                    <= voltage_v
                    <= limits["max_voltage"]
                )
            ):
                trip("TELEMETRY_LIMIT_EXCEEDED")

            # Non-atomic multi-register snapshot: freshness, latency and
            # physical stop are NOT proven by offline tests.
            # 只有通过所有检查后才到达模拟发送入口。
            try:
                return robot.send_action(action)
            except Exception as exc:
                trip("ACTION_DISPATCH_FAILED:" + type(exc).__name__)



    def send_action_checked(self, action):
        """Use exactly the same protected dispatch entry."""
        return self.send_action(action)


    # -- Read-only proxies (no lock needed) -----------------------------------

    @property
    def observation_features(self) -> dict:
        return self._robot.observation_features

    @property
    def action_features(self) -> dict:
        return self._robot.action_features

    @property
    def name(self) -> str:
        return self._robot.name

    @property
    def robot_type(self) -> str:
        return self._robot.robot_type

    @property
    def cameras(self):
        return getattr(self._robot, "cameras", {})

    @property
    def is_connected(self) -> bool:
        return self._robot.is_connected

    @property
    def inner(self) -> Robot:
        """Access the underlying robot (e.g. for connect/disconnect)."""
        return self._robot
