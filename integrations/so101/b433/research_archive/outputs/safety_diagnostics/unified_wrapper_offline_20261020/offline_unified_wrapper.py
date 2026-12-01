
"""Offline-only unified safety dispatch.

This module intentionally accepts only the built-in memory simulator.
It is NOT a real robot driver and must not be deployed to hardware.
"""

import math
from dataclasses import dataclass
from threading import Lock


class SafetyStop(RuntimeError):
    pass


@dataclass(frozen=True)
class Telemetry:
    load: float
    current: float
    temperature: float
    voltage: float
    status65: int


@dataclass(frozen=True)
class Limits:
    max_load: float
    max_current: float
    max_temperature: float
    min_voltage: float
    max_voltage: float


class MemoryRobot:
    """No serial ports, motor bus or hardware imports."""

    def __init__(self):
        self.telemetry = Telemetry(0, 0, 25, 12, 0)
        self.sent = []
        self.read_error = False
        self.send_error = False

    def read_telemetry(self):
        if self.read_error:
            raise OSError("Simulated telemetry failure")
        return self.telemetry

    def send_action(self, action):
        if self.send_error:
            raise OSError("Simulated dispatch failure")
        self.sent.append(action)
        return action


class UnifiedSafetyWrapper:
    """Offline candidate. All dispatch must pass preflight."""

    def __init__(self, robot, limits=None):
        if type(robot) is not MemoryRobot:
            raise TypeError("Only MemoryRobot is permitted")

        if limits is not None and type(limits) is not Limits:
            raise TypeError("Invalid limits")

        self._robot = robot
        self._limits = limits
        self._lock = Lock()
        self.fault_latched = False
        self.fault_reason = None

    def _stop(self, reason):
        self.fault_latched = True
        self.fault_reason = reason
        raise SafetyStop(reason)

    def _check_limits(self):
        limits = self._limits

        if limits is None:
            self._stop("UNVERIFIED_HARDWARE_LIMITS")

        values = (
            limits.max_load,
            limits.max_current,
            limits.max_temperature,
            limits.min_voltage,
            limits.max_voltage,
        )

        if any(
            type(v) not in (int, float)
            or not math.isfinite(v)
            for v in values
        ):
            self._stop("INVALID_SAFETY_LIMITS")

        if (
            limits.max_load <= 0
            or limits.max_current <= 0
            or limits.max_temperature <= 0
            or limits.min_voltage <= 0
            or limits.max_voltage <= limits.min_voltage
        ):
            self._stop("INVALID_SAFETY_LIMITS")

        return limits

    def _check_telemetry(self, t, limits):
        if type(t) is not Telemetry:
            self._stop("INVALID_TELEMETRY_TYPE")

        if type(t.status65) is not int:
            self._stop("INVALID_STATUS65")

        if not 0 <= t.status65 <= 255:
            self._stop("INVALID_STATUS65")

        # Conservative offline policy:
        # do not invent individual vendor fault-bit meanings.
        if t.status65 != 0:
            self._stop(f"SERVO_STATUS65_NONZERO:{t.status65}")

        values = (
            t.load,
            t.current,
            t.temperature,
            t.voltage,
        )

        if any(
            type(v) not in (int, float)
            or not math.isfinite(v)
            for v in values
        ):
            self._stop("INVALID_TELEMETRY_VALUE")

        if (
            abs(t.load) > limits.max_load
            or t.current < 0
            or t.current > limits.max_current
            or t.temperature < 0
            or t.temperature > limits.max_temperature
            or not limits.min_voltage <= t.voltage <= limits.max_voltage
        ):
            self._stop("TELEMETRY_LIMIT_EXCEEDED")

    def send_action(self, action):
        with self._lock:
            if self.fault_latched:
                raise SafetyStop(
                    f"FAULT_LATCHED:{self.fault_reason}"
                )

            # No limits -> fail closed, before even reading.
            limits = self._check_limits()

            try:
                telemetry = self._robot.read_telemetry()
            except Exception as exc:
                self._stop(
                    f"TELEMETRY_READ_FAILED:{type(exc).__name__}"
                )

            self._check_telemetry(telemetry, limits)

            if type(action) is not dict or not action:
                self._stop("INVALID_ACTION")

            for key, value in action.items():
                if (
                    type(key) is not str
                    or type(value) not in (int, float)
                    or not math.isfinite(value)
                ):
                    self._stop("INVALID_ACTION")

            # All gates precede the sole dispatch point.
            try:
                return self._robot.send_action(action)
            except Exception as exc:
                self._stop(
                    f"DISPATCH_FAILED:{type(exc).__name__}"
                )

    def send_action_checked(self, action):
        # No separate bypass: identical protected entry.
        return self.send_action(action)
