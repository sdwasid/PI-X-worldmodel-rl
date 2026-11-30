"""Single-use, offline-only SO-ARM101 initialization state machine.

Only the exact in-memory SimulatedMotorBus is accepted. No hardware adapter,
connection, configuration, torque write, or hardware authorization is provided.
Run from this repository so the unchanged preflight helpers are importable.
"""

import math
from dataclasses import asdict, dataclass
from enum import Enum
from threading import Event, Lock, RLock

from scripts.so101_safety_preflight import (
    MOTORS,
    POSITION_MARGIN,
    TEMP_LIMIT,
    MotorState,
    check_motor,
    simulated_states,
)


class InitializationState(str, Enum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    CHECKING_LIVE_STATE = "CHECKING_LIVE_STATE"
    SYNCING_GOALS = "SYNCING_GOALS"
    VERIFYING_GOALS = "VERIFYING_GOALS"
    OFFLINE_SUCCESS = "OFFLINE_SUCCESS"
    STOP_REQUESTED = "STOP_REQUESTED"
    STOP = "STOP"


@dataclass(frozen=True)
class InitializationResult:
    state: InitializationState
    reason: str | None
    failure_state: InitializationState | None
    attempted_goals: tuple[str, ...]
    verified_goals: tuple[str, ...]
    transitions: tuple[InitializationState, ...]

    @property
    def offline_success(self):
        return self.state is InitializationState.OFFLINE_SUCCESS

    @property
    def hardware_startup_authorized(self):
        # Deliberately not an initializer argument or a configurable flag.
        return False

    def to_dict(self):
        return {
            **asdict(self),
            "mode": "offline",
            "offline_success": self.offline_success,
            "hardware_startup_authorized": self.hardware_startup_authorized,
            "position_unit": "raw_encoder_count",
            "position_margin": POSITION_MARGIN,
            "temperature_limit": TEMP_LIMIT,
        }


@dataclass(frozen=True)
class BusOperation:
    kind: str
    motor: str
    register: str
    value: object = None


@dataclass(frozen=True)
class BusFault:
    """Declarative fault at the Nth operation on one motor/register.

    Actions: raise (read/write), return (read), drop_write (write), or
    write_then_raise (write). There are no executable fault callbacks.
    """

    kind: str
    motor: str
    register: str
    occurrence: int = 1
    action: str = "raise"
    value: object = None
    error: BaseException | None = None


_REGISTERS = {
    "torque": "Torque_Enable",
    "mode": "Operating_Mode",
    "present": "Present_Position",
    "goal": "Goal_Position",
    "low": "Min_Position_Limit",
    "high": "Max_Position_Limit",
    "temperature": "Present_Temperature",
}


def default_calibration():
    """Synthetic fixture, never the user's real calibration file."""
    return {
        state.name: {"id": index, "range_min": state.low, "range_max": state.high}
        for index, state in enumerate(simulated_states(), start=1)
    }


class SimulatedMotorBus:
    """Injectable in-memory register bank; intentionally no connect/enable API.

    Public registers allow arranging offline scenarios. This is an accidental
    hardware-injection guard, not a sandbox for hostile Python code.
    """

    __slots__ = ("_counts", "faults", "operations", "registers")

    def __init__(self, registers=None, *, faults=()):
        if registers is None:
            registers = {
                state.name: {
                    "ID": index,
                    **{
                        register: getattr(state, field)
                        for field, register in _REGISTERS.items()
                    },
                }
                for index, state in enumerate(simulated_states(), start=1)
            }
        if type(registers) is not dict or any(
            type(name) is not str or type(values) is not dict
            for name, values in registers.items()
        ):
            raise TypeError("Simulated registers must be plain dictionaries")
        self.registers = {name: values.copy() for name, values in registers.items()}
        self.faults = tuple(faults)
        self.operations = []
        self._counts = {}

    def validate(self):
        # Public fixture data must not become an executable hardware proxy.
        if type(self.registers) is not dict or any(
            type(name) is not str or type(values) is not dict
            for name, values in self.registers.items()
        ):
            raise TypeError("Simulated registers must be plain dictionaries")
        if (
            type(self.operations) is not list
            or type(self.faults) is not tuple
            or type(self._counts) is not dict
        ):
            raise TypeError("Simulated logs, faults and counters must be plain data")
        if set(self.registers) != set(MOTORS):
            raise ValueError("Exactly six known motors are required")
        keys = set()
        for fault in self.faults:
            if type(fault) is not BusFault:
                raise ValueError("Faults must be declarative BusFault records")
            if fault.kind not in ("read", "write") or fault.motor not in MOTORS:
                raise ValueError("Invalid fault operation or motor")
            if fault.register not in {*_REGISTERS.values(), "ID"}:
                raise ValueError("Invalid fault register")
            if type(fault.occurrence) is not int or fault.occurrence < 1:
                raise ValueError("Fault occurrence must be a positive integer")
            actions = (
                ("raise", "return")
                if fault.kind == "read"
                else ("raise", "drop_write", "write_then_raise")
            )
            if fault.action not in actions:
                raise ValueError("Fault action does not match operation")
            if fault.error is not None and not isinstance(fault.error, BaseException):
                raise ValueError("Fault error must be an exception")
            key = (fault.kind, fault.motor, fault.register, fault.occurrence)
            if key in keys:
                raise ValueError("Duplicate fault trigger")
            keys.add(key)

    def _operation(self, kind, motor, register, value=None):
        self.operations.append(BusOperation(kind, motor, register, value))
        key = (kind, motor, register)
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return next(
            (
                fault
                for fault in self.faults
                if (fault.kind, fault.motor, fault.register, fault.occurrence)
                == (*key, count)
            ),
            None,
        )

    @staticmethod
    def _raise(fault):
        if fault.error is not None:
            raise fault.error
        raise OSError(
            f"Simulated communication failure: {fault.motor}/{fault.register}"
        )

    def read(self, register, motor):
        fault = self._operation("read", motor, register)
        if fault is not None:
            if fault.action == "raise":
                self._raise(fault)
            if fault.action == "return":
                return fault.value
        return self.registers[motor][register]

    def write(self, register, motor, value):
        fault = self._operation("write", motor, register, value)
        if register != "Goal_Position":
            raise ValueError("Only simulated Goal_Position writes are allowed")
        _integer(self.registers[motor]["Torque_Enable"], f"{motor}/Torque_Enable", 0, 0)
        value = _integer(value, f"{motor}/Goal_Position", 0, 4095)
        if fault is not None:
            if fault.action == "raise":
                self._raise(fault)
            if fault.action == "drop_write":
                return
        self.registers[motor][register] = value
        if fault is not None and fault.action == "write_then_raise":
            self._raise(fault)


def _integer(value, label, low, high):
    # Do not coerce malformed telemetry (including strings/bools) into safe data.
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid finite numeric data: {label}")
    if int(value) != value or not low <= value <= high:
        raise ValueError(f"Invalid integer or range: {label}")
    return int(value)


class SafeInitialization:
    """Validate all six joints, synchronize simulated goals, and verify.

    A STOP is latched. No retry, rollback, reset, or torque operation is offered.
    Every run is single-use, including unsuccessful runs. Result objects are
    historical snapshots; no result can authorize hardware startup.
    """

    def __init__(self, bus=None, calibration=None, *, mode="offline"):
        self._bus = bus
        self._calibration_input = calibration
        self._mode = mode
        self._state = InitializationState.CREATED
        self._transitions = [self._state]
        self._reason = None
        self._failure_state = None
        self._attempted = []
        self._verified = []
        self._expected_goals = {}
        self._lock = RLock()
        self._run_admission = Lock()
        self._stop_requested = Event()
        self._stop_request_lock = RLock()
        self._stop_requests = {}
        self._io_active = False

    @property
    def _stop_request_info(self):
        return self._stop_requests.get("first")

    @property
    def state(self):
        if self._state is InitializationState.STOP:
            return InitializationState.STOP
        if self._stop_request_info is not None:
            return (
                InitializationState.STOP_REQUESTED
                if self._io_active
                else InitializationState.STOP
            )
        return self._state

    @property
    def result(self):
        with self._lock:
            return InitializationResult(
                state=self.state,
                reason=self._reason,
                failure_state=self._failure_state,
                attempted_goals=tuple(self._attempted),
                verified_goals=tuple(self._verified),
                transitions=tuple(self._transitions),
            )

    def _check_active(self):
        if (
            self._stop_request_info is not None
            or self._state is InitializationState.STOP
        ):
            raise RuntimeError("STOP is latched or requested")

    def _transition(self, state):
        with self._lock:
            self._check_active()
            self._state = state
            self._transitions.append(state)
            self._check_active()

    def _finish_stop(self):
        # Drop any transition recorded by a reentrant signal after the stop
        # request. The request is irreversible even within a Python operation.
        terminal = (InitializationState.STOP_REQUESTED, InitializationState.STOP)
        history = self._transitions
        for index, state in enumerate(history):
            if state in terminal:
                end = index + (state is InitializationState.STOP_REQUESTED)
                history = history[:end]
                break
        self._state = InitializationState.STOP
        # Publish a complete history so a reentrant stop cannot append twice.
        self._transitions = [*history, InitializationState.STOP]
        self._record_stop_reason()

    def _record_stop_reason(self):
        if self._reason is not None:
            return
        self._failure_state, reason = self._stop_request_info
        # The stop state has already been recorded. Even an exception's broken
        # __str__ cannot undo STOP or obscure the phase of the first request.
        self._reason = "Safety stop (reason unavailable)"
        try:
            self._reason = (
                f"{type(reason).__name__}: {reason}"
                if isinstance(reason, BaseException)
                else str(reason)
            )
        except BaseException:  # noqa: BLE001
            self._reason = "Safety stop (reason unavailable)"

    def stop(self, reason):
        """Request STOP immediately, then latch it without any bus operation.

        Another thread waits at most for the currently admitted I/O operation.
        A reentrant caller inside that operation receives STOP_REQUESTED until
        it unwinds, then STOP. Never claim completion while I/O can still finish.
        This is a cooperative software gate, not a physical emergency stop.
        """
        # The published cause is the authoritative latch, independently of the
        # I/O lock. Event.set() is only a notification: its internal lock is not
        # reentrant, so only the first caller may signal it, outside this lock.
        request_info = (self._state, reason)
        with self._stop_request_lock:
            # One built-in operation avoids a Python check/assignment window
            # in which a reentrant caller could publish a cause we overwrite.
            first_request = (
                self._stop_requests.setdefault("first", request_info) is request_info
            )
        if first_request:
            self._stop_requested.set()
        with self._lock:
            if self._io_active and self._state is not InitializationState.STOP:
                self._state = InitializationState.STOP_REQUESTED
                if self._transitions[-1] is not self._state:
                    self._transitions.append(self._state)
                self._record_stop_reason()
            else:
                self._finish_stop()
            return self.result

    def _validate_configuration(self):
        if self._mode != "offline":
            raise ValueError(
                "Only offline simulation is supported; hardware startup is forbidden"
            )
        if self._bus is None:
            self._bus = SimulatedMotorBus()
        # Never probe an arbitrary object's properties or methods to decide whether
        # it is simulated. A real bus or subclass is rejected before any access.
        if type(self._bus) is not SimulatedMotorBus:
            raise TypeError("Only the built-in in-memory SimulatedMotorBus is accepted")
        self._bus.validate()
        calibration = self._calibration_input
        if calibration is None:
            calibration = default_calibration()
        if type(calibration) is not dict or set(calibration) != set(MOTORS):
            raise ValueError("Calibration must contain exactly the six known motors")
        self._calibration = {}
        ids = set()
        for name in MOTORS:
            cal = calibration[name]
            if type(cal) is not dict:
                raise ValueError(f"Invalid calibration: {name}")
            motor_id = _integer(cal["id"], f"{name}/calibration.id", 1, 253)
            low = _integer(cal["range_min"], f"{name}/calibration.range_min", 0, 4095)
            high = _integer(cal["range_max"], f"{name}/calibration.range_max", 0, 4095)
            if motor_id in ids or high - low <= 2 * POSITION_MARGIN:
                raise ValueError(
                    f"Duplicate motor ID or insufficient calibration range: {name}"
                )
            ids.add(motor_id)
            self._calibration[name] = {
                "id": motor_id,
                "range_min": low,
                "range_max": high,
            }

    def _snapshot(self):
        """Read fresh raw registers from every joint, never a historical report."""
        with self._lock:
            self._check_active()
            self._bus.validate()
        states = {}
        for name in MOTORS:
            cal = self._calibration[name]
            motor_id = _integer(self._read_register("ID", name), f"{name}/ID", 1, 253)
            if motor_id != cal["id"]:
                raise ValueError(f"Calibration ID mismatch: {name}")
            values = {}
            for field, register in _REGISTERS.items():
                upper = TEMP_LIMIT if field == "temperature" else 4095
                values[field] = _integer(
                    self._read_register(register, name), f"{name}/{register}", 0, upper
                )
            state = MotorState(name=name, **values)
            if state.low != cal["range_min"] or state.high != cal["range_max"]:
                raise ValueError(f"Calibration limits mismatch: {name}")
            errors = check_motor(state)
            if errors:
                raise ValueError(f"{name}: {'; '.join(errors)}")
            states[name] = state
        return states

    def _read_register(self, register, name):
        with self._lock:
            try:
                self._io_active = True
                self._check_active()  # Admission of this single simulated read.
                value = self._bus.read(register, name)
                self._check_active()
                return value
            finally:
                self._io_active = False
                if self._stop_request_info is not None:
                    self._finish_stop()

    def _write_goal(self, name, goal):
        with self._lock:
            try:
                self._io_active = True
                self._check_active()  # Admission of this single simulated write.
                self._attempted.append(name)
                self._bus.write("Goal_Position", name, goal)
                self._check_active()
                self._expected_goals[name] = goal
            finally:
                self._io_active = False
                if self._stop_request_info is not None:
                    self._finish_stop()

    def _verify_synced(self, states):
        for name, expected in self._expected_goals.items():
            state = states[name]
            if state.goal != expected:
                raise ValueError(f"Goal readback mismatch: {name}")
            if state.present != expected:
                raise ValueError(f"Position moved after synchronization: {name}")

    def run(self):
        # Only admission, transitions, and individual I/O use the state lock.
        # A concurrent stop or duplicate run must not wait for all six writes.
        owns_run = False
        try:
            # This lock is intentionally never released: each instance is
            # single-use. Duplicates publish STOP before waiting for an I/O lock.
            if not self._run_admission.acquire(blocking=False):
                return self.stop("Repeated initialization is forbidden")
            owns_run = True
            with self._lock:
                if self._state is not InitializationState.CREATED:
                    return self.stop(
                        "Repeated initialization is forbidden; create a new offline instance"
                    )
                self._transition(InitializationState.VALIDATING)
            self._validate_configuration()
            self._transition(InitializationState.CHECKING_LIVE_STATE)
            self._snapshot()
            self._transition(InitializationState.SYNCING_GOALS)
            for name in MOTORS:
                before = self._snapshot()
                self._verify_synced(before)
                goal = before[name].present
                self._write_goal(name, goal)
                after = self._snapshot()
                self._verify_synced(after)
                with self._lock:
                    self._check_active()
                    self._verified.append(name)
            self._transition(InitializationState.VERIFYING_GOALS)
            self._verify_synced(self._snapshot())
            self._transition(InitializationState.OFFLINE_SUCCESS)
        except BaseException as exc:  # noqa: BLE001
            # Also fail closed on operator interruption/SystemExit. There is
            # deliberately no finally-block bus write, retry, or cleanup I/O.
            if owns_run:
                # The owner's I/O frame has unwound even if its flag cleanup
                # was interrupted. A duplicate run must never clear this flag.
                with self._lock:
                    self._io_active = False
            self.stop(exc)
        return self.result
