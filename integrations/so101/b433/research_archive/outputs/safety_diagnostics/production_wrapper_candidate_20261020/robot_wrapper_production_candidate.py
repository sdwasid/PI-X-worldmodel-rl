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
        """HX-30HM safety candidate. Hardware deployment NOT approved."""
        import math

        with self._lock:

            if getattr(self, "_hx30hm_fault_latched", False):
                raise RuntimeError("HX30HM_FAULT_LATCHED")

            def trip(reason):
                self._hx30hm_fault_latched = True
                self._hx30hm_fault_reason = reason
                raise RuntimeError(reason)

            # 未提供经过审核的参数时，默认拒绝发送。
            limits = getattr(self, "_hx30hm_approved_limits", None)

            required = (
                "max_load",
                "max_current",
                "max_temperature",
                "min_voltage",
                "max_voltage",
            )

            if not isinstance(limits, dict):
                trip("HX30HM_LIMITS_NOT_APPROVED")

            if any(k not in limits for k in required):
                trip("HX30HM_LIMITS_INCOMPLETE")

            for key in required:
                value = limits[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    trip("HX30HM_INVALID_LIMITS")

            if limits["max_voltage"] <= limits["min_voltage"]:
                trip("HX30HM_INVALID_VOLTAGE_LIMITS")

            robot = self._robot

            if getattr(robot, "robot_type", None) != "so101_follower":
                trip("HX30HM_UNSUPPORTED_ROBOT")

            # 保留真实 Wrapper 原有的关节限位检查。
            try:
                self._validate_joint_limits_locked(action)
            except Exception as exc:
                trip("HX30HM_JOINT_REJECTED:" + type(exc).__name__)

            bus = getattr(robot, "bus", None)
            if bus is None:
                trip("HX30HM_BUS_UNAVAILABLE")

            # 所有遥测必须成功读取。
            # normalize=False 不意味着跳过负载符号解码。
            try:
                readings = {
                    "load": bus.read("Present_Load", "gripper", normalize=False),
                    "current": bus.read("Present_Current", "gripper", normalize=False),
                    "temperature": bus.read(
                        "Present_Temperature", "gripper", normalize=False
                    ),
                    "voltage": bus.read(
                        "Present_Voltage", "gripper", normalize=False
                    ),
                    "status": bus.read("Status", "gripper", normalize=False),
                }
            except Exception as exc:
                trip("HX30HM_READ_FAILURE:" + type(exc).__name__)

            for key, value in readings.items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    trip("HX30HM_INVALID_TELEMETRY:" + key)

            status = readings["status"]
            if not isinstance(status, int) or not 0 <= status <= 255:
                trip("HX30HM_INVALID_STATUS65")

            # Bit0~5: 电压/传感器/温度/电流/角度/过载。
            # Bit6~7 未定义；任何非零状态均 fail-closed。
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
                    <= readings["voltage"]
                    <= limits["max_voltage"]
                )
            ):
                trip("HX30HM_TELEMETRY_LIMIT_EXCEEDED")

            try:
                return robot.send_action(action)
            except Exception as exc:
                trip("HX30HM_DISPATCH_FAILED:" + type(exc).__name__)


    def send_action_checked(self, action):
        """Same protected entry as send_action."""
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
