import pytest

from overload_guard import (
    OverloadGuard,
    OverloadLimits,
    OverloadSafetyError,
)


LIMITS = OverloadLimits(
    max_load=100,
    max_current=100,
    max_temperature=45,
)


def test_normal_telemetry():
    guard = OverloadGuard(LIMITS)

    assert guard.check({
        "load": 10,
        "current": 10,
        "temperature": 30,
    })

    assert not guard.fault_latched


@pytest.mark.parametrize(
    "telemetry",
    [
        {"load": 10000, "current": 10, "temperature": 30},
        {"load": 10, "current": 10000, "temperature": 30},
        {"load": 10, "current": 10, "temperature": 100},
        {"load": None, "current": 10, "temperature": 30},
        {"load": float("nan"), "current": 10, "temperature": 30},
        {},
    ],
)
def test_invalid_or_overload_telemetry(telemetry):
    guard = OverloadGuard(LIMITS)

    with pytest.raises(OverloadSafetyError):
        guard.check(telemetry)

    assert guard.fault_latched


def test_missing_thresholds():
    guard = OverloadGuard()

    with pytest.raises(OverloadSafetyError):
        guard.check({
            "load": 10,
            "current": 10,
            "temperature": 30,
        })

    assert guard.fault_latched


def test_fault_latch():
    guard = OverloadGuard(LIMITS)

    with pytest.raises(OverloadSafetyError):
        guard.check({
            "load": 10000,
            "current": 10,
            "temperature": 30,
        })

    with pytest.raises(OverloadSafetyError):
        guard.check({
            "load": 10,
            "current": 10,
            "temperature": 30,
        })

    assert guard.fault_latched
