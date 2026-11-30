"""Offline regressions for reentry while STOP itself is being published.

Only public stop/run calls are triggered by tracing; the built-in memory bus
is unchanged. The deadlock probe lives in a bounded subprocess so a regression
fails the test rather than hanging the entire offline test suite.
"""

import json
import linecache
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from so101_residual.safe_initialization import (
    InitializationState,
    SafeInitialization,
    SimulatedMotorBus,
)


def at_line(frame, event, method, marker):
    return (
        event == "line"
        and frame.f_code is method.__code__
        and marker in linecache.getline(frame.f_code.co_filename, frame.f_lineno)
    )


def assert_completed_stop(machine, bus, result):
    assert result.state is InitializationState.STOP
    assert machine.state is InitializationState.STOP
    assert result.offline_success is False
    assert result.hardware_startup_authorized is False
    assert result.reason == "first stop"
    assert result.failure_state is InitializationState.CREATED
    assert result.transitions == (
        InitializationState.CREATED,
        InitializationState.STOP,
    )
    assert bus.operations == []
    repeated = machine.run()
    assert repeated == result
    assert bus.operations == []


def test_reentrant_stop_while_event_set_holds_internal_lock_does_not_deadlock():
    script = r"""
import json
import linecache
import sys
import threading

from so101_residual.safe_initialization import SafeInitialization, SimulatedMotorBus

bus = SimulatedMotorBus()
machine = SafeInitialization(bus)
observations = {}

def trace(frame, event, arg):
    if (
        not observations
        and event == 'line'
        and frame.f_code is threading.Event.set.__code__
        and frame.f_locals.get('self') is machine._stop_requested
        and linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            == 'self._flag = True'
    ):
        observations['entered'] = True
        observations['nested'] = machine.stop('nested stop').to_dict()
    return trace

sys.settrace(trace)
try:
    result = machine.stop('first stop')
finally:
    sys.settrace(None)

print(json.dumps({
    'observations': observations,
    'result': result.to_dict(),
    'repeat': machine.run().to_dict(),
    'operation_count': len(bus.operations),
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(completed.stdout)
    assert report["observations"]["entered"] is True
    assert report["operation_count"] == 0
    for result in (
        report["observations"]["nested"],
        report["result"],
        report["repeat"],
    ):
        assert result["state"] == "STOP"
        assert result["reason"] == "first stop"
        assert result["failure_state"] == "CREATED"
        assert result["transitions"] == ["CREATED", "STOP"]
        assert result["offline_success"] is False
        assert result["hardware_startup_authorized"] is False


def test_reentrant_stop_after_cause_publication_preserves_first_reason():
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if not observations and at_line(
            frame, event, SafeInitialization.stop, "self._stop_requested.set()"
        ):
            observations["published"] = machine._stop_request_info
            observations["nested"] = machine.stop("nested stop")
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.stop("first stop")
    finally:
        sys.settrace(previous_trace)

    assert observations["published"] == (InitializationState.CREATED, "first stop")
    assert_completed_stop(machine, bus, observations["nested"])
    assert_completed_stop(machine, bus, result)


def test_reentrant_stop_before_publication_keeps_first_published_cause():
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if not observations and (
            at_line(frame, event, SafeInitialization.stop, "self._stop_request_info =")
            or at_line(
                frame, event, SafeInitialization.stop, "self._stop_requests.setdefault("
            )
        ):
            observations["entered"] = True
            observations["nested"] = machine.stop("first stop")
            observations["published"] = machine._stop_request_info
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.stop("outer unpublished cause")
    finally:
        sys.settrace(previous_trace)

    assert observations.get("entered") is True
    assert observations["published"] == (InitializationState.CREATED, "first stop")
    assert machine._stop_request_info == observations["published"]
    assert_completed_stop(machine, bus, observations["nested"])
    assert_completed_stop(machine, bus, result)
    assert_completed_stop(machine, bus, machine.run())


def test_published_request_blocks_run_before_event_notification():
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if not observations and at_line(
            frame, event, SafeInitialization.stop, "self._stop_requested.set()"
        ):
            observations["notification"] = machine._stop_requested.is_set()
            observations["raw_state"] = machine._state
            observations["state"] = machine.state
            observations["run"] = machine.run()
            observations["operations"] = tuple(bus.operations)
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.stop("first stop")
    finally:
        sys.settrace(previous_trace)

    assert observations["notification"] is False
    assert observations["raw_state"] is InitializationState.CREATED
    assert observations["state"] is InitializationState.STOP
    assert observations["operations"] == ()
    assert_completed_stop(machine, bus, observations["run"])
    assert_completed_stop(machine, bus, result)


def test_admitted_io_finishes_stop_before_event_notification():
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    io_paused = threading.Event()
    notification_paused = threading.Event()
    release_io = threading.Event()
    release_notification = threading.Event()
    runner_finished = threading.Event()
    stopper_finished = threading.Event()
    observations = {}
    results = {}
    errors = []

    def trace(frame, event, arg):
        if not io_paused.is_set() and at_line(
            frame, event, SafeInitialization._write_goal, "self._bus.write("
        ):
            observations["operations_before"] = tuple(bus.operations)
            io_paused.set()
            if not release_io.wait(10):
                errors.append("Timed out waiting to release admitted memory write")
        elif not notification_paused.is_set() and at_line(
            frame, event, SafeInitialization.stop, "self._stop_requested.set()"
        ):
            notification_paused.set()
            if not release_notification.wait(10):
                errors.append("Timed out waiting to release STOP notification")
        elif (
            event == "return"
            and frame.f_code is SafeInitialization._write_goal.__code__
        ):
            observations["io_exit"] = (
                machine._state,
                machine._io_active,
                tuple(machine._transitions),
            )
        return trace

    def run_initialization():
        try:
            results["run"] = machine.run()
        except BaseException as exc:  # noqa: BLE001 - asserted outside the thread
            errors.append(exc)
        finally:
            runner_finished.set()

    def request_stop():
        try:
            results["stop"] = machine.stop("first stop")
        except BaseException as exc:  # noqa: BLE001 - asserted outside the thread
            errors.append(exc)
        finally:
            stopper_finished.set()

    runner = threading.Thread(target=run_initialization, daemon=True)
    stopper = threading.Thread(target=request_stop, daemon=True)
    previous_trace = threading.gettrace()
    reached_io = reached_notification = completed_before_notification = False
    try:
        threading.settrace(trace)
        runner.start()
        reached_io = io_paused.wait(5)
        if reached_io:
            stopper.start()
            reached_notification = notification_paused.wait(5)
            if reached_notification:
                observations["notification"] = machine._stop_requested.is_set()
                observations["pending_state"] = machine.state
                release_io.set()
                completed_before_notification = runner_finished.wait(5)
                observations["stopper_finished"] = stopper_finished.is_set()
                observations["operations_after"] = tuple(bus.operations)
    finally:
        release_io.set()
        release_notification.set()
        runner.join(timeout=5)
        if stopper.ident is not None:
            stopper.join(timeout=5)
        threading.settrace(previous_trace)

    assert reached_io and reached_notification
    assert completed_before_notification
    assert not runner.is_alive() and not stopper.is_alive()
    assert not errors
    assert observations["notification"] is False
    assert observations["pending_state"] is InitializationState.STOP_REQUESTED
    assert observations["stopper_finished"] is False
    exit_state, exit_active, exit_history = observations["io_exit"]
    assert exit_state is InitializationState.STOP
    assert exit_active is False
    assert exit_history[-1] is InitializationState.STOP
    assert exit_history.count(InitializationState.STOP) == 1
    after_request = observations["operations_after"][
        len(observations["operations_before"]) :
    ]
    assert len(after_request) == 1
    assert after_request[0].kind == "write"
    for result in results.values():
        assert result.state is InitializationState.STOP
        assert result.reason == "first stop"
        assert result.failure_state is InitializationState.SYNCING_GOALS
        assert result.offline_success is False
        assert result.hardware_startup_authorized is False
    assert machine.run().state is InitializationState.STOP
    assert tuple(bus.operations) == observations["operations_after"]


@pytest.mark.parametrize("boundary", ("state_publication", "history_publication"))
def test_reentrant_finish_stop_records_terminal_state_once(boundary):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    observations = {}

    def trace(frame, event, arg):
        if (
            observations
            or event != "line"
            or frame.f_code is not (SafeInitialization._finish_stop.__code__)
        ):
            return trace
        line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
        reached = (
            "self._state = InitializationState.STOP" in line
            if boundary == "state_publication"
            else (
                "self._transitions.append(self._state)" in line
                or "self._transitions = [" in line
                or (
                    "self._transitions =" in line and "InitializationState.STOP" in line
                )
            )
        )
        if reached:
            observations["entered"] = True
            observations["nested"] = machine.stop("nested stop")
        return trace

    previous_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        result = machine.stop("first stop")
    finally:
        sys.settrace(previous_trace)

    assert observations.get("entered") is True, "The STOP boundary must be reached"
    assert_completed_stop(machine, bus, result)
    assert_completed_stop(machine, bus, observations["nested"])
