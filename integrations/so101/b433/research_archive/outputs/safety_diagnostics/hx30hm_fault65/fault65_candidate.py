
"""HX-30HM register 65 offline candidate.

No hardware access.
All nonzero values fail closed.
Individual fault bits are intentionally not named until verified.
"""

class ServoSafetyError(RuntimeError):
    pass


class HX30HMFaultGuard:

    REGISTER = 65
    LENGTH = 1

    def __init__(self):
        self.fault_latched = False
        self.fault_reason = None

    def _stop(self, reason):
        self.fault_latched = True
        self.fault_reason = reason
        raise ServoSafetyError(reason)

    def check(self, status):

        if self.fault_latched:
            raise ServoSafetyError(
                f"FAULT_LATCHED: {self.fault_reason}"
            )

        if type(status) is not int:
            self._stop("INVALID_STATUS_TYPE")

        if not 0 <= status <= 255:
            self._stop("INVALID_STATUS_RANGE")

        if status != 0:
            self._stop(f"SERVO_STATUS_NONZERO: {status}")

        return True

    def communication_failure(self):
        self._stop("COMMUNICATION_FAILURE")
