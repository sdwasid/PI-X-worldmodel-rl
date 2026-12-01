
"""Offline-only HX-30HM integrated safety candidate.

Inherits the tested single-lock action dispatch.
Real hardware connections are forbidden by the base class.
"""

from offline_real_joint_atomic import AtomicOfflineWrapper

from hx30hm_status65_decoder import (
    decode_status65,
    Status65Error,
)


class HX30HMIntegratedOfflineWrapper(AtomicOfflineWrapper):

    def _check_telemetry(self, telemetry, limits):

        # Reject missing or malformed telemetry before accessing status.
        if telemetry is None:
            self._stop("TELEMETRY_UNAVAILABLE")

        try:
            raw_status = telemetry.status65
        except AttributeError:
            self._stop("STATUS65_UNAVAILABLE")

        try:
            result = decode_status65(raw_status)
        except Status65Error as exc:
            self._stop(str(exc))

        if result.is_fault:
            self._stop(
                "HX30HM_STATUS65_FAULT:"
                + ",".join(result.faults)
            )

        # Preserve the previously tested load/current/
        # temperature/voltage validation.
        return super()._check_telemetry(
            telemetry, limits
        )
