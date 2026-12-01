
"""HX-30HM Status65 offline fault decoder.

Based on the supplied vendor register description.
No serial access, hardware access, or motor control.
"""

from dataclasses import dataclass


FAULT_BITS = {
    0: "VOLTAGE_FAULT",
    1: "SENSOR_FAULT",
    2: "TEMPERATURE_FAULT",
    3: "CURRENT_FAULT",
    4: "ANGLE_FAULT",
    5: "OVERLOAD_FAULT",
}

UNKNOWN_MASK = 0b11000000


class Status65Error(ValueError):
    pass


@dataclass(frozen=True)
class Status65Result:
    raw: int
    faults: tuple[str, ...]

    @property
    def is_fault(self):
        return bool(self.faults)


def decode_status65(value):

    if type(value) is not int:
        raise Status65Error("INVALID_STATUS65_TYPE")

    if not 0 <= value <= 255:
        raise Status65Error("INVALID_STATUS65_RANGE")

    faults = []

    for bit, name in FAULT_BITS.items():
        if value & (1 << bit):
            faults.append(name)

    if value & UNKNOWN_MASK:
        faults.append("UNKNOWN_STATUS_BITS")

    return Status65Result(
        raw=value,
        faults=tuple(faults),
    )
