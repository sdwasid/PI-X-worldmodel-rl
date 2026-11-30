"""Safety initialization regression tests: exclusively in-memory motor buses."""

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from itertools import pairwise
from pathlib import Path

import pytest

from so101_residual.safe_initialization import (
    MOTORS,
    BusFault,
    InitializationState,
    SafeInitialization,
    SimulatedMotorBus,
    default_calibration,
)

REGISTERS = (
    "ID",
    "Torque_Enable",
    "Operating_Mode",
    "Present_Position",
    "Goal_Position",
    "Min_Position_Limit",
    "Max_Position_Limit",
    "Present_Temperature",
)
INVALID_VALUES = (
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="positive-infinity"),
    pytest.param(-float("inf"), id="negative-infinity"),
    pytest.param(True, id="boolean"),
    pytest.param(None, id="none"),
    pytest.param("2000", id="string"),
    pytest.param(1.25, id="fractional"),
)


def writes(bus):
    return [operation for operation in bus.operations if operation.kind == "write"]


def assert_stopped(machine, result):
    assert machine.state is InitializationState.STOP
    assert machine.result == result
    assert result.state is InitializationState.STOP
    assert result.offline_success is False
    assert result.hardware_startup_authorized is False
    assert isinstance(result.reason, str) and result.reason
    assert isinstance(result.failure_state, InitializationState)
    assert result.transitions[-1] is InitializationState.STOP
    assert InitializationState.OFFLINE_SUCCESS not in result.transitions


def test_defaults_produce_offline_success_without_hardware_authorization():
    machine = SafeInitialization()
    assert machine.state is InitializationState.CREATED

    result = machine.run()

    assert machine.result == result
    assert machine.state is InitializationState.OFFLINE_SUCCESS
    assert result.state is InitializationState.OFFLINE_SUCCESS
    assert result.offline_success is True
    assert result.hardware_startup_authorized is False
    assert result.reason is None
    assert result.failure_state is None
    assert result.attempted_goals == tuple(MOTORS)
    assert result.verified_goals == tuple(MOTORS)
    assert result.transitions[0] is InitializationState.CREATED
    assert result.transitions[-1] is InitializationState.OFFLINE_SUCCESS
    assert InitializationState.STOP not in result.transitions
    assert set(result.transitions) == {
        InitializationState.CREATED,
        InitializationState.VALIDATING,
        InitializationState.CHECKING_LIVE_STATE,
        InitializationState.SYNCING_GOALS,
        InitializationState.VERIFYING_GOALS,
        InitializationState.OFFLINE_SUCCESS,
    }
    with pytest.raises(FrozenInstanceError):
        result.hardware_startup_authorized = True


def test_sync_uses_each_live_position_and_never_writes_torque_or_configuration():
    bus = SimulatedMotorBus()
    positions = {name: 1600 + index * 100 for index, name in enumerate(MOTORS)}
    for name, position in positions.items():
        bus.registers[name]["Present_Position"] = position
        assert bus.registers[name]["Goal_Position"] == 0

    result = SafeInitialization(bus).run()

    assert result.offline_success is True
    assert [(op.motor, op.register, op.value) for op in writes(bus)] == [
        (name, "Goal_Position", positions[name]) for name in MOTORS
    ]
    for name, position in positions.items():
        assert bus.registers[name]["Goal_Position"] == position
        assert bus.registers[name]["Present_Position"] == position
        assert bus.registers[name]["Torque_Enable"] == 0
        assert bus.registers[name]["Operating_Mode"] == 0
        assert bus.registers[name]["Min_Position_Limit"] == 1000
        assert bus.registers[name]["Max_Position_Limit"] == 3000


def test_every_write_has_full_six_joint_validation_before_and_after():
    bus = SimulatedMotorBus()
    result = SafeInitialization(bus).run()
    assert result.offline_success
    expected_reads = {(name, register) for name in MOTORS for register in REGISTERS}
    write_indices = [i for i, op in enumerate(bus.operations) if op.kind == "write"]
    boundaries = [-1, *write_indices, len(bus.operations)]
    for start, end in pairwise(boundaries):
        reads = {
            (op.motor, op.register)
            for op in bus.operations[start + 1 : end]
            if op.kind == "read"
        }
        assert reads == expected_reads


@pytest.mark.parametrize("name", MOTORS)
@pytest.mark.parametrize("register", REGISTERS)
def test_read_communication_failure_on_any_joint_stops_before_writing(name, register):
    bus = SimulatedMotorBus(faults=(BusFault("read", name, register),))
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert not writes(bus)
    assert not result.attempted_goals
    assert not result.verified_goals
    last = bus.operations[-1]
    assert (last.kind, last.motor, last.register) == ("read", name, register)


@pytest.mark.parametrize("name", MOTORS)
@pytest.mark.parametrize("register", REGISTERS)
@pytest.mark.parametrize("occurrence", (3, 14))
def test_read_communication_failure_during_sync_and_final_verification(
    name, register, occurrence
):
    bus = SimulatedMotorBus(
        faults=(BusFault("read", name, register, occurrence=occurrence),)
    )
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    expected_attempts = tuple(MOTORS[:1]) if occurrence == 3 else tuple(MOTORS)
    expected_verified = () if occurrence == 3 else tuple(MOTORS)
    assert result.attempted_goals == expected_attempts
    assert result.verified_goals == expected_verified
    assert tuple(op.motor for op in writes(bus)) == expected_attempts
    last = bus.operations[-1]
    assert (last.kind, last.motor, last.register) == ("read", name, register)
    operations = tuple(bus.operations)
    assert machine.run().state is InitializationState.STOP
    assert tuple(bus.operations) == operations


@pytest.mark.parametrize("register", REGISTERS)
@pytest.mark.parametrize("invalid", INVALID_VALUES)
def test_invalid_register_values_fail_closed(register, invalid):
    bus = SimulatedMotorBus()
    bus.registers[MOTORS[-1]][register] = invalid
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert not writes(bus)


@pytest.mark.parametrize("field", ("id", "range_min", "range_max"))
@pytest.mark.parametrize("invalid", INVALID_VALUES)
def test_invalid_calibration_values_fail_before_any_bus_access(field, invalid):
    bus = SimulatedMotorBus()
    calibration = default_calibration()
    calibration[MOTORS[-1]][field] = invalid
    machine = SafeInitialization(bus, calibration)

    result = machine.run()

    assert_stopped(machine, result)
    assert bus.operations == []


@pytest.mark.parametrize("name", MOTORS)
@pytest.mark.parametrize(
    "position", (-1, 0, 999, 1000, 1149, 1150, 2850, 2851, 3000, 3001, 4096)
)
def test_out_of_range_or_insufficient_margin_stops_all_joints(name, position):
    bus = SimulatedMotorBus()
    bus.registers[name]["Present_Position"] = position
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert not writes(bus)


@pytest.mark.parametrize("position", (1151, 2849))
def test_positions_just_inside_strict_margin_are_accepted(position):
    bus = SimulatedMotorBus()
    for name in MOTORS:
        bus.registers[name]["Present_Position"] = position
    result = SafeInitialization(bus).run()
    assert result.offline_success
    assert all(bus.registers[name]["Goal_Position"] == position for name in MOTORS)


@pytest.mark.parametrize("name", MOTORS)
@pytest.mark.parametrize("temperature", (-1, 46, 100))
def test_abnormal_temperature_stops_before_any_write(name, temperature):
    bus = SimulatedMotorBus()
    bus.registers[name]["Present_Temperature"] = temperature
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert not writes(bus)


@pytest.mark.parametrize("temperature", (0, 45))
def test_temperature_boundaries_match_existing_preflight(temperature):
    bus = SimulatedMotorBus()
    for name in MOTORS:
        bus.registers[name]["Present_Temperature"] = temperature
    assert SafeInitialization(bus).run().offline_success


@pytest.mark.parametrize("name", MOTORS)
@pytest.mark.parametrize(
    "register,value",
    (("Torque_Enable", 1), ("Torque_Enable", -1), ("Operating_Mode", 1)),
)
def test_enabled_torque_or_unexpected_mode_stops_without_attempting_disable(
    name, register, value
):
    bus = SimulatedMotorBus()
    bus.registers[name][register] = value
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert not writes(bus)
    assert bus.registers[name][register] == value


@pytest.mark.parametrize(
    "register,value",
    (
        ("ID", 0),
        ("ID", 7),
        ("Goal_Position", -1),
        ("Goal_Position", 4096),
        ("Min_Position_Limit", -1),
        ("Max_Position_Limit", 4096),
        ("Min_Position_Limit", 1001),
        ("Max_Position_Limit", 2999),
        ("Min_Position_Limit", 3000),
        ("Min_Position_Limit", 3001),
    ),
)
def test_invalid_id_goal_or_limits_are_rejected(register, value):
    bus = SimulatedMotorBus()
    bus.registers[MOTORS[0]][register] = value
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert not writes(bus)


def test_duplicate_live_motor_ids_are_rejected():
    bus = SimulatedMotorBus()
    bus.registers[MOTORS[1]]["ID"] = bus.registers[MOTORS[0]]["ID"]
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert not writes(bus)


@pytest.mark.parametrize(
    "field,value",
    (
        ("id", 0),
        ("id", 254),
        ("range_min", -1),
        ("range_max", 4096),
        ("range_min", 3000),
        ("range_min", 3001),
    ),
)
def test_invalid_calibration_ranges_and_ids_rejected_without_io(field, value):
    calibration = default_calibration()
    calibration[MOTORS[0]][field] = value
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)
    assert_stopped(machine, machine.run())
    assert bus.operations == []


def test_duplicate_calibration_motor_ids_rejected_without_io():
    calibration = default_calibration()
    calibration[MOTORS[1]]["id"] = calibration[MOTORS[0]]["id"]
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)
    assert_stopped(machine, machine.run())
    assert bus.operations == []


@pytest.mark.parametrize("field", ("id", "range_min", "range_max"))
def test_missing_calibration_field_rejected_without_io(field):
    calibration = default_calibration()
    del calibration[MOTORS[-1]][field]
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)
    assert_stopped(machine, machine.run())
    assert bus.operations == []


@pytest.mark.parametrize("calibration", ([], (), "calibration", 1, True))
def test_non_dict_calibration_rejected_without_io(calibration):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)

    assert_stopped(machine, machine.run())
    assert bus.operations == []


@pytest.mark.parametrize("entry", (None, [], (), "joint", 1, True))
def test_non_dict_calibration_entry_rejected_without_io(entry):
    calibration = default_calibration()
    calibration[MOTORS[-1]] = entry
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)

    assert_stopped(machine, machine.run())
    assert bus.operations == []


@pytest.mark.parametrize("name", MOTORS)
def test_missing_bus_joint_rejected_without_writing(name):
    bus = SimulatedMotorBus()
    del bus.registers[name]
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert not writes(bus)


def test_unexpected_bus_joint_rejected_without_writing():
    bus = SimulatedMotorBus()
    bus.registers["unexpected_joint"] = dict(bus.registers[MOTORS[0]])
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert not writes(bus)


@pytest.mark.parametrize("name", MOTORS)
def test_missing_calibration_joint_rejected_without_io(name):
    calibration = default_calibration()
    del calibration[name]
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)
    assert_stopped(machine, machine.run())
    assert bus.operations == []


def test_extra_calibration_joint_rejected_without_io():
    calibration = default_calibration()
    calibration["unexpected_joint"] = dict(calibration[MOTORS[0]])
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, calibration)
    assert_stopped(machine, machine.run())
    assert bus.operations == []


@pytest.mark.parametrize("register", REGISTERS)
def test_missing_register_rejected_without_writing(register):
    bus = SimulatedMotorBus()
    del bus.registers[MOTORS[-1]][register]
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert not writes(bus)


@pytest.mark.parametrize("failed_index", range(6))
@pytest.mark.parametrize("action", ("raise", "write_then_raise"))
def test_partial_write_failure_stops_without_retry_or_rollback(failed_index, action):
    name = MOTORS[failed_index]
    bus = SimulatedMotorBus(
        faults=(BusFault("write", name, "Goal_Position", action=action),)
    )
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert result.attempted_goals == tuple(MOTORS[: failed_index + 1])
    assert result.verified_goals == tuple(MOTORS[:failed_index])
    assert [op.motor for op in writes(bus)] == list(MOTORS[: failed_index + 1])
    assert bus.operations[-1].kind == "write"
    for index, motor in enumerate(MOTORS):
        written = index < failed_index or (
            index == failed_index and action == "write_then_raise"
        )
        assert bus.registers[motor]["Goal_Position"] == (2000 if written else 0)
        assert bus.registers[motor]["Torque_Enable"] == 0


@pytest.mark.parametrize("failed_index", range(6))
def test_dropped_goal_write_fails_readback_and_stops_remaining_joints(failed_index):
    name = MOTORS[failed_index]
    bus = SimulatedMotorBus(
        faults=(BusFault("write", name, "Goal_Position", action="drop_write"),)
    )
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert result.attempted_goals == tuple(MOTORS[: failed_index + 1])
    assert result.verified_goals == tuple(MOTORS[:failed_index])
    assert [op.motor for op in writes(bus)] == list(MOTORS[: failed_index + 1])
    assert bus.registers[name]["Goal_Position"] == 0


@pytest.mark.parametrize("readback", (0, 1999, 2001, float("nan")))
def test_inconsistent_goal_readback_stops_even_when_memory_contains_correct_target(
    readback,
):
    bus = SimulatedMotorBus(
        faults=(
            BusFault(
                "read",
                MOTORS[0],
                "Goal_Position",
                occurrence=3,
                action="return",
                value=readback,
            ),
        )
    )
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    assert result.attempted_goals == (MOTORS[0],)
    assert result.verified_goals == ()
    assert bus.registers[MOTORS[0]]["Goal_Position"] == 2000
    assert [op.motor for op in writes(bus)] == [MOTORS[0]]


@pytest.mark.parametrize(
    "register,value",
    (
        ("Present_Position", 0),
        ("Present_Position", float("nan")),
        ("Torque_Enable", 1),
        ("Present_Temperature", 46),
        ("Operating_Mode", 1),
        ("Min_Position_Limit", 1001),
    ),
)
def test_any_joint_becoming_unsafe_before_first_write_blocks_all_writes(
    register, value
):
    bus = SimulatedMotorBus(
        faults=(
            BusFault(
                "read", MOTORS[-1], register, occurrence=2, action="return", value=value
            ),
        )
    )
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert not writes(bus)


@pytest.mark.parametrize(
    "register,value",
    (
        ("Present_Position", 2100),
        ("Goal_Position", 1999),
        ("Torque_Enable", 1),
        ("Present_Temperature", 46),
    ),
)
@pytest.mark.parametrize("occurrence", (3, 4))
def test_drift_or_unsafe_state_during_sync_prevents_next_joint_write(
    register, value, occurrence
):
    bus = SimulatedMotorBus(
        faults=(
            BusFault(
                "read",
                MOTORS[0],
                register,
                occurrence=occurrence,
                action="return",
                value=value,
            ),
        )
    )
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert [op.motor for op in writes(bus)] == [MOTORS[0]]


def test_post_write_check_rechecks_unsynchronized_joints_too():
    bus = SimulatedMotorBus(
        faults=(
            BusFault(
                "read",
                MOTORS[-1],
                "Present_Temperature",
                occurrence=3,
                action="return",
                value=46,
            ),
        )
    )
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert [op.motor for op in writes(bus)] == [MOTORS[0]]


@pytest.mark.parametrize(
    "register,value",
    (
        ("Goal_Position", 0),
        ("Present_Position", 2100),
        ("Present_Temperature", 46),
        ("Torque_Enable", 1),
    ),
)
def test_final_complete_verification_can_veto_success(register, value):
    # One initial snapshot, two snapshots per write, then the final snapshot.
    bus = SimulatedMotorBus(
        faults=(
            BusFault(
                "read", MOTORS[0], register, occurrence=14, action="return", value=value
            ),
        )
    )
    machine = SafeInitialization(bus)
    result = machine.run()
    assert_stopped(machine, result)
    assert result.attempted_goals == tuple(MOTORS)
    assert len(writes(bus)) == 6


@pytest.mark.parametrize("kind,occurrence", (("read", 1), ("read", 3), ("write", 1)))
@pytest.mark.parametrize(
    "exception_type", (OSError, RuntimeError, ValueError, KeyboardInterrupt, SystemExit)
)
def test_exceptions_and_interruptions_are_converted_to_terminal_stop(
    kind, occurrence, exception_type
):
    bus = SimulatedMotorBus(
        faults=(
            BusFault(
                kind,
                MOTORS[0],
                "Goal_Position",
                occurrence=occurrence,
                error=exception_type("injected"),
            ),
        )
    )
    machine = SafeInitialization(bus)

    result = machine.run()

    assert_stopped(machine, result)
    last = bus.operations[-1]
    assert (last.kind, last.motor, last.register) == (kind, MOTORS[0], "Goal_Position")
    assert all(bus.registers[name]["Torque_Enable"] == 0 for name in MOTORS)


@pytest.mark.parametrize("first_succeeds", (False, True))
def test_repeated_initialization_stops_and_never_accesses_bus_again(first_succeeds):
    faults = () if first_succeeds else (BusFault("read", MOTORS[0], "Goal_Position"),)
    bus = SimulatedMotorBus(faults=faults)
    machine = SafeInitialization(bus)
    first_result = machine.run()
    assert first_result.offline_success is first_succeeds
    operations = tuple(bus.operations)

    for _ in range(3):
        result = machine.run()
        assert result.state is InitializationState.STOP
        assert result.offline_success is False
        assert result.hardware_startup_authorized is False
        assert result.reason
        assert machine.state is InitializationState.STOP
        assert machine.result == result
        assert tuple(bus.operations) == operations
    assert first_result.offline_success is first_succeeds


@pytest.mark.parametrize(
    "mode", ("real", "hardware", "simulation", "OFFLINE", "", None, True)
)
def test_non_offline_modes_rejected_before_any_bus_access(mode):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus, mode=mode)
    assert_stopped(machine, machine.run())
    assert bus.operations == []


def test_foreign_bus_is_rejected_without_reading_even_its_attributes():
    accesses = []

    class ForeignBus:
        def __getattribute__(self, name):
            accesses.append(name)
            raise AssertionError("An untrusted bus must never be accessed")

    machine = SafeInitialization(ForeignBus())
    assert_stopped(machine, machine.run())
    assert accesses == []


def test_subclass_cannot_smuggle_hardware_methods_into_offline_simulation():
    calls = []

    class ExternalBus(SimulatedMotorBus):
        def validate(self):
            calls.append("validate")
            super().validate()

        def read(self, *args, **kwargs):
            calls.append("read")
            raise RuntimeError("External bus read must not be called")

        def write(self, *args, **kwargs):
            calls.append("write")
            raise RuntimeError("External bus write must not be called")

    bus = ExternalBus()
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    # run() deliberately catches BaseException; raising pytest.fail inside a
    # callback alone would be swallowed and could falsely pass this test.
    assert calls == []
    assert bus.operations == []


@pytest.mark.parametrize(
    "fault",
    (
        None,
        {},
        "not-a-fault",
        BusFault("connect", MOTORS[0], "ID"),
        BusFault("read", "unexpected_joint", "ID"),
        BusFault("read", MOTORS[0], "Unknown_Register"),
        BusFault("read", MOTORS[0], "ID", occurrence=0),
        BusFault("read", MOTORS[0], "ID", occurrence=-1),
        BusFault("read", MOTORS[0], "ID", occurrence=True),
        BusFault("read", MOTORS[0], "ID", occurrence=1.0),
        BusFault("read", MOTORS[0], "ID", occurrence=None),
        BusFault("read", MOTORS[0], "ID", occurrence="1"),
        BusFault("read", MOTORS[0], "ID", action="drop_write"),
        BusFault("read", MOTORS[0], "ID", action="write_then_raise"),
        BusFault("write", MOTORS[0], "Goal_Position", action="return"),
        BusFault("read", MOTORS[0], "ID", action="unknown"),
        BusFault("read", MOTORS[0], "ID", error="not-an-exception"),
    ),
)
def test_invalid_fault_configuration_rejected_before_io(fault):
    bus = SimulatedMotorBus(faults=(fault,))
    machine = SafeInitialization(bus)

    assert_stopped(machine, machine.run())
    assert bus.operations == []


def test_duplicate_fault_trigger_rejected_before_io():
    fault = BusFault("read", MOTORS[0], "ID")
    bus = SimulatedMotorBus(faults=(fault, fault))
    machine = SafeInitialization(bus)

    assert_stopped(machine, machine.run())
    assert bus.operations == []


@pytest.mark.parametrize("method", ("read", "write", "validate"))
def test_simulated_bus_rejects_instance_method_replacement(method):
    bus = SimulatedMotorBus()
    calls = []

    def replacement(*args, **kwargs):
        calls.append((args, kwargs))

    with pytest.raises(AttributeError):
        setattr(bus, method, replacement)
    assert SafeInitialization(bus).run().offline_success
    assert calls == []


@pytest.mark.parametrize(
    "field", ("registers", "joint_registers", "operations", "faults", "_counts")
)
def test_foreign_bus_storage_rejected_without_accessing_it(field):
    calls = []

    class ForeignStorage:
        def __getattribute__(self, name):
            calls.append(name)
            raise RuntimeError("Foreign storage must never be accessed")

        def __iter__(self):
            calls.append("__iter__")
            raise RuntimeError("Foreign storage must never be iterated")

        def __getitem__(self, key):
            calls.append(("__getitem__", key))
            raise RuntimeError("Foreign storage must never be indexed")

    bus = SimulatedMotorBus()
    foreign = ForeignStorage()
    if field == "joint_registers":
        bus.registers[MOTORS[-1]] = foreign
    else:
        setattr(bus, field, foreign)
    machine = SafeInitialization(bus)

    assert_stopped(machine, machine.run())
    assert calls == []
    assert machine.result.attempted_goals == ()


@pytest.mark.parametrize(
    "register,value",
    (
        ("Torque_Enable", 1),
        ("Torque_Enable", 0),
        ("Operating_Mode", 0),
        ("ID", 2),
        ("Present_Position", 2000),
        ("Min_Position_Limit", 1000),
        ("Max_Position_Limit", 3000),
    ),
)
def test_simulator_itself_rejects_non_goal_writes(register, value):
    bus = SimulatedMotorBus()
    original = dict(bus.registers[MOTORS[0]])
    with pytest.raises(ValueError):
        bus.write(register, MOTORS[0], value)
    assert bus.registers[MOTORS[0]] == original


def test_simulator_itself_rejects_goal_write_with_torque_enabled():
    bus = SimulatedMotorBus()
    bus.registers[MOTORS[0]]["Torque_Enable"] = 1
    with pytest.raises(ValueError):
        bus.write("Goal_Position", MOTORS[0], 2000)
    assert bus.registers[MOTORS[0]]["Goal_Position"] == 0


def test_independent_defaults_do_not_share_mutable_motor_or_calibration_state():
    first = SimulatedMotorBus()
    second = SimulatedMotorBus()
    first.registers[MOTORS[0]]["Torque_Enable"] = 1
    assert second.registers[MOTORS[0]]["Torque_Enable"] == 0
    first_calibration = default_calibration()
    first_calibration[MOTORS[0]]["range_min"] = 1234
    assert default_calibration()[MOTORS[0]]["range_min"] == 1000


def test_module_import_and_default_run_need_no_robot_driver_or_network():
    # Isolated process prevents previously imported driver modules masking imports.
    script = """
import importlib.abc
import socket
import sys

class RejectHardwareImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lerobot', 'serial', 'scservo_sdk', 'dynamixel_sdk', 'torch'}:
            raise AssertionError('Forbidden hardware import: ' + fullname)

def reject_socket(*args, **kwargs):
    raise AssertionError('Network access is forbidden')

sys.meta_path.insert(0, RejectHardwareImports())
socket.socket = reject_socket
from so101_residual.safe_initialization import SafeInitialization
result = SafeInitialization().run()
assert result.offline_success
assert result.hardware_startup_authorized is False
"""
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_exception_with_broken_message_still_latches_stop():
    class BrokenMessageError(Exception):
        def __str__(self):
            raise RuntimeError("formatting failed")

    bus = SimulatedMotorBus(
        faults=(BusFault("read", MOTORS[0], "ID", error=BrokenMessageError()),)
    )
    machine = SafeInitialization(bus)
    assert_stopped(machine, machine.run())
    assert not writes(bus)
    assert len(bus.operations) == 1


@pytest.mark.parametrize("run_first", (False, True))
def test_explicit_stop_latches_without_bus_activity(run_first):
    bus = SimulatedMotorBus()
    machine = SafeInitialization(bus)
    if run_first:
        assert machine.run().offline_success
    operations = tuple(bus.operations)

    result = machine.stop("manual offline stop")

    assert result.state is InitializationState.STOP
    assert result.offline_success is False
    assert result.hardware_startup_authorized is False
    assert result.reason == "manual offline stop"
    assert machine.run().state is InitializationState.STOP
    assert tuple(bus.operations) == operations


def run_cli(*args):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, str(root / "scripts" / "so101_safe_initialization.py"), *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_cli_default_is_offline_and_prints_no_hardware_authorization():
    completed = run_cli()
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["mode"] == "offline"
    assert report["state"] == "OFFLINE_SUCCESS"
    assert report["offline_success"] is True
    assert report["hardware_startup_authorized"] is False
    assert report["attempted_goals"] == list(MOTORS)
    assert report["verified_goals"] == list(MOTORS)


@pytest.mark.parametrize(
    "arguments",
    (
        ("--mode", "real"),
        ("--enable",),
        ("--enable-torque",),
        ("--port", "forbidden-test-port"),
    ),
)
def test_cli_rejects_hardware_options_and_reports_stop(arguments):
    completed = run_cli(*arguments)
    assert completed.returncode == 1
    report = json.loads(completed.stdout)
    assert report["state"] == "STOP"
    assert report["offline_success"] is False
    assert report["hardware_startup_authorized"] is False
    assert report["attempted_goals"] == []


def test_cli_creates_explicit_offline_report(tmp_path):
    path = tmp_path / "offline-result.json"
    completed = run_cli("--report", str(path))
    assert completed.returncode == 0, completed.stderr
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report == json.loads(completed.stdout)
    assert report["offline_success"] is True
    assert report["hardware_startup_authorized"] is False


@pytest.mark.parametrize("failure", ("existing", "directory", "missing-parent"))
def test_cli_report_write_failure_reports_stop_and_preserves_existing_file(
    tmp_path, failure
):
    if failure == "existing":
        path = tmp_path / "existing-report.json"
        path.write_text("preserve this report", encoding="utf-8")
    elif failure == "directory":
        path = tmp_path
    else:
        path = tmp_path / "does-not-exist" / "report.json"

    completed = run_cli("--report", str(path))

    assert completed.returncode == 1
    report = json.loads(completed.stdout)
    assert report["state"] == "STOP"
    assert report["offline_success"] is False
    assert report["hardware_startup_authorized"] is False
    assert report["reason"]
    if failure == "existing":
        assert path.read_text(encoding="utf-8") == "preserve this report"


@pytest.fixture
def tracked_cli(monkeypatch):
    from scripts import so101_safe_initialization as cli

    machine = SafeInitialization()
    monkeypatch.setattr(cli, "SafeInitialization", lambda: machine)
    return cli, machine


@pytest.mark.parametrize(
    "error",
    (
        OSError("stdout failed"),
        SystemExit(0),
        SystemExit(2),
        KeyboardInterrupt("output interrupted"),
    ),
)
def test_cli_output_failure_latches_stop_and_returns_failure(
    tracked_cli, monkeypatch, capsys, error
):
    cli, machine = tracked_cli
    calls = []

    def failed_print(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    monkeypatch.setattr("builtins.print", failed_print)

    exit_code = cli.main([])

    assert exit_code == 1
    assert machine.state is InitializationState.STOP
    assert machine.result.offline_success is False
    assert machine.result.hardware_startup_authorized is False
    assert machine.result.reason
    assert calls
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "error",
    (
        OSError("initialization failed"),
        SystemExit(0),
        SystemExit(2),
        KeyboardInterrupt("initialization interrupted"),
    ),
)
def test_cli_run_exception_is_not_mistaken_for_successful_help_exit(
    tracked_cli, monkeypatch, capsys, error
):
    cli, machine = tracked_cli
    calls = []

    def failed_run():
        calls.append("run")
        raise error

    monkeypatch.setattr(machine, "run", failed_run)

    exit_code = cli.main([])

    assert exit_code == 1
    assert calls == ["run"]
    assert_stopped(machine, machine.result)
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "STOP"
    assert report["offline_success"] is False
    assert report["hardware_startup_authorized"] is False
    assert report["attempted_goals"] == []


@pytest.mark.parametrize(
    "error", (ValueError("JSON failed"), SystemExit(0), KeyboardInterrupt())
)
def test_cli_serialization_failure_never_escapes_or_returns_success(
    tracked_cli, monkeypatch, capsys, error
):
    cli, machine = tracked_cli
    calls = []

    def failed_dumps(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    monkeypatch.setattr(cli.json, "dumps", failed_dumps)

    exit_code = cli.main([])

    assert exit_code == 1
    assert machine.state is InitializationState.STOP
    assert machine.result.offline_success is False
    assert machine.result.hardware_startup_authorized is False
    assert calls
    assert capsys.readouterr().out == ""


def test_cli_help_exits_without_running_initialization(
    tracked_cli, monkeypatch, capsys
):
    cli, machine = tracked_cli
    calls = []

    def unexpected_run():
        calls.append("run")
        raise RuntimeError("Help must not run initialization")

    monkeypatch.setattr(machine, "run", unexpected_run)

    assert cli.main(["--help"]) == 0
    assert machine.state is InitializationState.CREATED
    assert calls == []
    assert "usage:" in capsys.readouterr().out
