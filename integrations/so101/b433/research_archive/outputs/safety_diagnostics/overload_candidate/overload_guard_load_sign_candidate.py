import math
from dataclasses import dataclass


class OverloadSafetyError(RuntimeError):
    pass


@dataclass(frozen=True)
class OverloadLimits:
    max_load: float
    max_current: float
    max_temperature: float


class OverloadGuard:
    def __init__(self, limits=None):
        self.limits = limits
        self.fault_latched = False

    def _fault(self, reason):
        self.fault_latched = True
        raise OverloadSafetyError(reason)

    def check(self, telemetry):
        if self.fault_latched:
            self._fault("Previous overload fault latched")

        if self.limits is None:
            self._fault("Overload thresholds not validated")

        if not isinstance(self.limits, OverloadLimits):
            self._fault("Invalid overload limits")

        for name in (
            "max_load",
            "max_current",
            "max_temperature",
        ):
            value = getattr(self.limits, name)

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                self._fault(f"Invalid threshold: {name}")

        if not isinstance(telemetry, dict):
            self._fault("Telemetry unavailable")

        for name, limit in (
            ("load", self.limits.max_load),
            ("current", self.limits.max_current),
            ("temperature", self.limits.max_temperature),
        ):
            value = telemetry.get(name)

            if (
                name == "load"
                and type(value) in (int, float)
                and math.isfinite(value)
            ):
                value = abs(value)

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                self._fault(f"Invalid telemetry: {name}")

            if value > limit:
                self._fault(f"Overload detected: {name}")

        return True
