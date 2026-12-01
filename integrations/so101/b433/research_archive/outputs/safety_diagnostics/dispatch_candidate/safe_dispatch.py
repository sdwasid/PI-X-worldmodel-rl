"""Offline-only safe dispatch prototype.

Not connected to real hardware.
Not a production-ready robot safety system.
"""

import math
import threading


class SafetyDispatchError(RuntimeError):
    pass


class SafeDispatch:
    def __init__(self, robot, status_reader, limits):
        self._robot = robot
        self._status_reader = status_reader
        self._limits = limits
        self._lock = threading.RLock()
        self.fault_latched = False

    def send_action(self, action):
        return self._dispatch(action)

    def send_action_checked(self, action):
        return self._dispatch(action)

    def _dispatch(self, action):
        with self._lock:
            if self.fault_latched:
                raise SafetyDispatchError("Fault already latched")

            try:
                if not isinstance(self._limits, dict):
                    raise SafetyDispatchError("Invalid limits")

                required = ("load", "current", "temperature")

                if any(k not in self._limits for k in required):
                    raise SafetyDispatchError("Missing safety limits")

                status = self._status_reader()

                if not isinstance(status, dict):
                    raise SafetyDispatchError("Telemetry unavailable")

                for name in required:
                    value = status.get(name)
                    limit = self._limits[name]

                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or isinstance(limit, bool)
                        or not isinstance(limit, (int, float))
                        or not math.isfinite(limit)
                        or limit <= 0
                    ):
                        raise SafetyDispatchError(
                            f"Invalid telemetry or limit: {name}"
                        )

                    if abs(value) > limit:
                        raise SafetyDispatchError(
                            f"Safety threshold exceeded: {name}"
                        )

                return self._robot.send_action(action)

            except Exception:
                self.fault_latched = True
                raise
