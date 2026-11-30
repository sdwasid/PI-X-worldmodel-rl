"""Independent STOP review regressions; only the in-memory bus is exercised.

Tracing schedules public run/stop calls at deterministic operation boundaries.
No driver, register proxy, executable bus callback, or hardware I/O is installed.
Assertions stay outside run(), which intentionally catches BaseException.
"""

import linecache
import sys
import threading

import pytest

from so101_residual.safe_initialization import (
    InitializationState,
    SafeInitialization,
    SimulatedMotorBus,
)


def at_call(frame, event, method, call):
    return (
        event == "line"
        and frame.f_code is method.__code__
        and call in linecache.getline(frame.f_code.co_filename, frame.f_lineno)
    )


def assert_terminal_stop(machine, result):
    assert result.state is InitializationState.STOP
    assert machine.state is InitializationState.STOP
    assert result.offline_success is False
    assert result.hardware_startup_authorized is False
    assert InitializationState.OFFLINE_SUCCESS not in result.transitions


def test_reentrant_public_stop_before_goal_write_prevents_all_further_operations():
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if not observations and at_call(
            frame, event, SafeInitialization.run, "self._write_goal("
        ):
            observations["stop"] = machine.stop("same-thread operator STOP")
            observations["operations"] = tuple(bus.operations)
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert observations, "The write boundary must actually have been reached"
    assert_terminal_stop(machine, observations["stop"])
    assert_terminal_stop(machine, result)
    assert tuple(bus.operations) == observations["operations"]
    assert not any(operation.kind == "write" for operation in bus.operations)


@pytest.mark.parametrize("phase", ("during_initial_reads", "after_first_write"))
def test_reentrant_public_stop_during_snapshot_prevents_next_read(phase):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if observations or not at_call(
            frame, event, SafeInitialization._snapshot, "self._read_register("
        ):
            return trace
        has_write = any(operation.kind == "write" for operation in bus.operations)
        phase_reached = (
            len(bus.operations) >= 3 and not has_write
            if phase == "during_initial_reads"
            else has_write
        )
        if phase_reached:
            observations["stop"] = machine.stop("STOP during snapshot")
            observations["operations"] = tuple(bus.operations)
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert observations, "The selected snapshot boundary must have been reached"
    assert_terminal_stop(machine, result)
    assert tuple(bus.operations) == observations["operations"]
    assert sum(operation.kind == "write" for operation in bus.operations) == (
        0 if phase == "during_initial_reads" else 1
    )


@pytest.mark.parametrize("second_action", ("stop", "duplicate_run"))
def test_concurrent_stop_or_duplicate_run_prevents_paused_run_from_writing(
    second_action,
):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    paused = threading.Event()
    resume = threading.Event()
    second_finished = threading.Event()
    results = {}
    errors = []

    def trace(frame, event, arg):
        if not paused.is_set() and at_call(
            frame, event, SafeInitialization.run, "self._write_goal("
        ):
            paused.set()
            if not resume.wait(10):
                errors.append("Timed out waiting to release the paused run")
        return trace

    def initial_run():
        try:
            results["initial"] = machine.run()
        except BaseException as exc:  # noqa: BLE001 - asserted in the test thread
            errors.append(exc)

    def second_call():
        try:
            results["second"] = (
                machine.stop("concurrent operator STOP")
                if second_action == "stop"
                else machine.run()
            )
        except BaseException as exc:  # noqa: BLE001 - asserted in the test thread
            errors.append(exc)
        finally:
            second_finished.set()

    runner = threading.Thread(target=initial_run, daemon=True)
    second = threading.Thread(target=second_call, daemon=True)
    previous_trace = threading.gettrace()
    reached_boundary = False
    stopped_while_paused = False
    operations_at_stop = ()
    try:
        threading.settrace(trace)
        runner.start()
        reached_boundary = paused.wait(5)
        if reached_boundary:
            second.start()
            stopped_while_paused = second_finished.wait(5)
            if stopped_while_paused:
                operations_at_stop = tuple(bus.operations)
    finally:
        resume.set()
        runner.join(timeout=5)
        if second.ident is not None:
            second.join(timeout=5)
        threading.settrace(previous_trace)

    assert reached_boundary, "The running thread must reach the write boundary"
    assert stopped_while_paused, "STOP must not wait for the entire run to finish"
    assert not runner.is_alive()
    assert not second.is_alive()
    assert not errors
    assert_terminal_stop(machine, results["second"])
    assert_terminal_stop(machine, results["initial"])
    assert tuple(bus.operations) == operations_at_stop
    assert not any(operation.kind == "write" for operation in bus.operations)


@pytest.mark.parametrize(
    "exception_type", (RuntimeError, KeyboardInterrupt, SystemExit)
)
def test_interruption_at_configuration_entry_latches_stop_without_bus_access(
    exception_type,
):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = []

    def trace(frame, event, arg):
        if not observations and at_call(
            frame, event, SafeInitialization.run, "self._validate_configuration("
        ):
            observations.append("injected")
            raise exception_type("interrupted before configuration")
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert observations == ["injected"]
    assert_terminal_stop(machine, result)
    assert bus.operations == []


@pytest.mark.parametrize("operation", ("read", "write"))
@pytest.mark.parametrize("second_action", ("stop", "duplicate_run"))
def test_reentrant_stop_inside_admitted_io_reports_pending_until_io_unwinds(
    operation, second_action
):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}
    method = (
        SafeInitialization._read_register
        if operation == "read"
        else SafeInitialization._write_goal
    )
    marker = "self._bus.read(" if operation == "read" else "self._bus.write("
    expected_phase = (
        InitializationState.CHECKING_LIVE_STATE
        if operation == "read"
        else InitializationState.SYNCING_GOALS
    )

    def trace(frame, event, arg):
        if not observations and at_call(frame, event, method, marker):
            observations["result"] = (
                machine.stop("STOP inside admitted I/O")
                if second_action == "stop"
                else machine.run()
            )
            observations["operations"] = tuple(bus.operations)
            observations["state"] = machine.state
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert observations, "The already-admitted bus call must have been reached"
    pending = observations["result"]
    assert pending.state is InitializationState.STOP_REQUESTED
    assert observations["state"] is InitializationState.STOP_REQUESTED
    assert pending.offline_success is False
    assert pending.hardware_startup_authorized is False
    assert pending.failure_state is expected_phase
    assert pending.reason == (
        "STOP inside admitted I/O"
        if second_action == "stop"
        else "Repeated initialization is forbidden"
    )
    assert_terminal_stop(machine, result)
    assert result.reason == pending.reason
    assert result.failure_state is expected_phase
    assert result.transitions[-1] is InitializationState.STOP
    after_request = bus.operations[len(observations["operations"]) :]
    assert len(after_request) == 1
    assert after_request[0].kind == operation

    operations_at_stop = tuple(bus.operations)
    assert_terminal_stop(machine, machine.run())
    assert tuple(bus.operations) == operations_at_stop


@pytest.mark.parametrize("operation", ("read", "write"))
def test_concurrent_duplicate_publishes_stop_before_waiting_for_admitted_io(
    operation,
):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    paused = threading.Event()
    resume = threading.Event()
    second_finished = threading.Event()
    results = {}
    errors = []
    method = (
        SafeInitialization._read_register
        if operation == "read"
        else SafeInitialization._write_goal
    )
    marker = "self._bus.read(" if operation == "read" else "self._bus.write("

    def trace(frame, event, arg):
        if not paused.is_set() and at_call(frame, event, method, marker):
            paused.set()
            if not resume.wait(10):
                errors.append("Timed out waiting to release the admitted I/O")
        return trace

    def initial_run():
        try:
            results["initial"] = machine.run()
        except BaseException as exc:  # noqa: BLE001 - checked in the test thread
            errors.append(exc)

    def duplicate_run():
        try:
            results["duplicate"] = machine.run()
        except BaseException as exc:  # noqa: BLE001 - checked in the test thread
            errors.append(exc)
        finally:
            second_finished.set()

    runner = threading.Thread(target=initial_run, daemon=True)
    second = threading.Thread(target=duplicate_run, daemon=True)
    previous_trace = threading.gettrace()
    reached_boundary = False
    requested_while_paused = False
    completed_while_paused = False
    operations_at_request = ()
    try:
        threading.settrace(trace)
        runner.start()
        reached_boundary = paused.wait(5)
        if reached_boundary:
            second.start()
            requested_while_paused = machine._stop_requested.wait(5)
            completed_while_paused = second_finished.is_set()
            operations_at_request = tuple(bus.operations)
    finally:
        resume.set()
        runner.join(timeout=5)
        if second.ident is not None:
            second.join(timeout=5)
        threading.settrace(previous_trace)

    assert reached_boundary, "The already-admitted bus call must have been reached"
    assert requested_while_paused, "Duplicate run must publish STOP before the I/O lock"
    assert not completed_while_paused, "Another thread must wait for admitted I/O"
    assert not runner.is_alive()
    assert not second.is_alive()
    assert not errors
    assert_terminal_stop(machine, results["initial"])
    assert_terminal_stop(machine, results["duplicate"])
    expected_phase = (
        InitializationState.CHECKING_LIVE_STATE
        if operation == "read"
        else InitializationState.SYNCING_GOALS
    )
    for result in results.values():
        assert result.reason == "Repeated initialization is forbidden"
        assert result.failure_state is expected_phase
    after_request = bus.operations[len(operations_at_request) :]
    assert len(after_request) == 1
    assert after_request[0].kind == operation


@pytest.mark.parametrize(
    "target_state",
    (
        InitializationState.VALIDATING,
        InitializationState.CHECKING_LIVE_STATE,
        InitializationState.SYNCING_GOALS,
        InitializationState.VERIFYING_GOALS,
        InitializationState.OFFLINE_SUCCESS,
    ),
)
def test_reentrant_stop_after_transition_check_cannot_restore_success(target_state):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if (
            not observations
            and at_call(
                frame, event, SafeInitialization._transition, "self._state = state"
            )
            and frame.f_locals["state"] is target_state
        ):
            observations["result"] = machine.stop("STOP after transition admission")
            observations["operations"] = tuple(bus.operations)
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert observations, "The selected transition must actually have been reached"
    assert_terminal_stop(machine, observations["result"])
    assert_terminal_stop(machine, result)
    assert result.reason == "STOP after transition admission"
    assert result.transitions[-1] is InitializationState.STOP
    assert result.transitions.count(InitializationState.STOP) == 1
    assert tuple(bus.operations) == observations["operations"]


@pytest.mark.parametrize("operation", ("read", "write"))
@pytest.mark.parametrize("repeat_stop", (False, True))
def test_stop_before_io_admission_never_regresses_to_stop_requested(
    operation, repeat_stop
):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}
    method = (
        SafeInitialization._read_register
        if operation == "read"
        else SafeInitialization._write_goal
    )

    def trace(frame, event, arg):
        if "stopped" not in observations and at_call(
            frame, event, method, "self._io_active = True"
        ):
            observations["stopped"] = machine.stop("STOP before I/O admission")
            observations["operations"] = tuple(bus.operations)
        elif "admission_state" not in observations and at_call(
            frame, event, method, "self._check_active()  # Admission"
        ):
            observations["admission_state"] = machine.state
            observations["admission_result"] = machine.result
            if repeat_stop:
                observations["repeated_stop"] = machine.stop("Repeated STOP")
                observations["repeated_state"] = machine.state
                observations["repeated_result"] = machine.result
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.run()
    finally:
        sys.settrace(previous_trace)

    assert "stopped" in observations, "The pre-admission boundary must be reached"
    assert "admission_state" in observations, "The I/O admission must be reached"
    assert observations["admission_state"] is InitializationState.STOP
    snapshots = [
        observations["stopped"],
        observations["admission_result"],
        result,
    ]
    if repeat_stop:
        assert observations["repeated_state"] is InitializationState.STOP
        snapshots.extend(
            (observations["repeated_stop"], observations["repeated_result"])
        )
    for snapshot in snapshots:
        assert_terminal_stop(machine, snapshot)
        assert snapshot.reason == "STOP before I/O admission"
        assert InitializationState.STOP_REQUESTED not in snapshot.transitions
        assert snapshot.transitions.count(InitializationState.STOP) == 1
    assert tuple(bus.operations) == observations["operations"]
