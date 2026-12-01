"""HX-30HM register 65 offline safety test.

No motor bus, serial port, or robot connection.
"""

class HX30HMFault(Exception):
    pass


class FaultGuard:
    def __init__(self):
        self.latched = False
        self.reason = None

    def check(self, status):
        if self.latched:
            raise HX30HMFault(
                f"FAULT_LATCHED: {self.reason}"
            )

        if type(status) is not int:
            self.latched = True
            self.reason = "INVALID_STATUS_TYPE"
            raise HX30HMFault(self.reason)

        if not 0 <= status <= 255:
            self.latched = True
            self.reason = "INVALID_STATUS_RANGE"
            raise HX30HMFault(self.reason)

        if status != 0:
            self.latched = True
            self.reason = f"SERVO_FAULT_STATUS_{status}"
            raise HX30HMFault(self.reason)

        return True


def test_normal():
    guard = FaultGuard()
    assert guard.check(0)
    print("NORMAL_STATUS: PASS")


def test_fault_values():
    for value in (1, 2, 4, 8, 16, 32, 64, 128, 255):
        guard = FaultGuard()

        try:
            guard.check(value)
        except HX30HMFault:
            pass
        else:
            raise AssertionError(value)

        assert guard.latched

        try:
            guard.check(0)
        except HX30HMFault:
            pass
        else:
            raise AssertionError("Fault latch failed")

    print("FAULT_AND_LATCH: PASS")


def test_invalid():
    for value in (-1, 256, None, True, 1.5, "0"):
        guard = FaultGuard()

        try:
            guard.check(value)
        except HX30HMFault:
            pass
        else:
            raise AssertionError(value)

        assert guard.latched

    print("INVALID_INPUT: PASS")


if __name__ == "__main__":
    test_normal()
    test_fault_values()
    test_invalid()

    print()
    print("HX30HM_FAULT65_OFFLINE_TEST: PASS")
    print("REAL_ROBOT_CONNECTED: NO")
    print("MOTOR_COMMANDS_SENT: 0")
