"""Single-interruption regressions for the offline I/O ownership boundary."""

import linecache
import sys

import pytest

from so101_residual.safe_initialization import (
    MOTORS,
    InitializationState,
    SafeInitialization,
    SimulatedMotorBus,
)


@pytest.mark.parametrize("operation", ("read", "write"))
@pytest.mark.parametrize("boundary", ("setup", "cleanup"))
@pytest.mark.parametrize(
    "exception_type", (RuntimeError, KeyboardInterrupt, SystemExit)
)
def test_single_io_interruption_clears_active_flag_and_latches_stop(
    operation, boundary, exception_type
):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    method = (
        SafeInitialization._read_register
        if operation == "read"
        else SafeInitialization._write_goal
    )
    observations = {}

    def trace(frame, event, arg):
        if (
            event != "line"
            or frame.f_code is not method.__code__
            or "injected" in observations
        ):
            return trace
        line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
        if boundary == "setup":
            if line == "self._io_active = True":
                observations["armed_frame"] = frame
                return trace
            selected = observations.get("armed_frame") is frame
        else:
            selected = line == "self._io_active = False"
        if selected:
            observations["injected"] = (operation, boundary)
            observations["active_at_injection"] = machine._io_active
            observations["operations"] = tuple(bus.operations)
            raise exception_type("single interruption at I/O ownership boundary")
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert observations.get("injected") == (operation, boundary)
    assert observations["active_at_injection"] is True
    assert result.state is InitializationState.STOP
    assert machine.state is InitializationState.STOP
    assert machine._io_active is False
    assert result.offline_success is False
    assert result.hardware_startup_authorized is False
    assert result.reason == (
        f"{exception_type.__name__}: single interruption at I/O ownership boundary"
    )
    assert result.failure_state is (
        InitializationState.CHECKING_LIVE_STATE
        if operation == "read"
        else InitializationState.SYNCING_GOALS
    )
    assert result.transitions[-1] is InitializationState.STOP
    assert result.transitions.count(InitializationState.STOP) == 1
    assert InitializationState.OFFLINE_SUCCESS not in result.transitions
    assert tuple(bus.operations) == observations["operations"]
    expected_writes = 1 if (operation, boundary) == ("write", "cleanup") else 0
    writes = [op for op in bus.operations if op.kind == "write"]
    assert len(writes) == expected_writes
    assert result.attempted_goals == tuple(MOTORS[:expected_writes])
    assert result.verified_goals == ()
    for index, name in enumerate(MOTORS):
        expected_goal = 2000 if index < expected_writes else 0
        assert bus.registers[name]["Goal_Position"] == expected_goal
        assert bus.registers[name]["Torque_Enable"] == 0

    for subsequent in (machine.run(), machine.stop("repeated STOP")):
        assert subsequent.state is InitializationState.STOP
        assert subsequent.reason == result.reason
        assert subsequent.hardware_startup_authorized is False
    assert machine._io_active is False
    assert tuple(bus.operations) == observations["operations"]


def test_duplicate_run_exception_cannot_clear_owners_admitted_write(monkeypatch):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    original_stop = machine.stop
    stop_calls = []
    observations = {}

    def fail_first_stop(reason):
        stop_calls.append(reason)
        if len(stop_calls) == 1:
            raise RuntimeError("single interruption in duplicate-run STOP")
        return original_stop(reason)

    monkeypatch.setattr(machine, "stop", fail_first_stop)

    def trace(frame, event, arg):
        if (
            not observations
            and event == "line"
            and frame.f_code is SafeInitialization._write_goal.__code__
            and "self._bus.write("
            in linecache.getline(frame.f_code.co_filename, frame.f_lineno)
        ):
            observations["before"] = tuple(bus.operations)
            observations["duplicate"] = machine.run()
            observations["active"] = machine._io_active
            observations["after_duplicate"] = tuple(bus.operations)
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert "duplicate" in observations, "The admitted write must be reached"
    assert len(stop_calls) >= 2
    pending = observations["duplicate"]
    assert pending.state is InitializationState.STOP_REQUESTED
    assert observations["active"] is True
    assert observations["after_duplicate"] == observations["before"]
    assert pending.offline_success is False
    assert pending.hardware_startup_authorized is False
    assert pending.reason == ("RuntimeError: single interruption in duplicate-run STOP")
    assert result.state is InitializationState.STOP
    assert machine.state is InitializationState.STOP
    assert machine._io_active is False
    assert result.reason == pending.reason
    assert result.hardware_startup_authorized is False
    after_request = bus.operations[len(observations["before"]) :]
    assert len(after_request) == 1
    assert after_request[0].kind == "write"
    assert after_request[0].motor == MOTORS[0]
    assert result.attempted_goals == (MOTORS[0],)
    assert result.verified_goals == ()
    operations = tuple(bus.operations)
    assert machine.run().state is InitializationState.STOP
    assert machine.stop("repeated STOP").state is InitializationState.STOP
    assert tuple(bus.operations) == operations
