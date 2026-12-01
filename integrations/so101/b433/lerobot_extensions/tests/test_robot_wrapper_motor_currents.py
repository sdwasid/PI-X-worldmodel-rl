from threading import Lock

import pytest

from lerobot.rollout.robot_wrapper import ThreadSafeRobot


class FakeMotorBus:
    def __init__(self):
        self.motors = {
            "shoulder_pan": object(),
            "shoulder_lift": object(),
            "elbow_flex": object(),
        }
        self.values = {
            "shoulder_pan": 100,
            "shoulder_lift": -200,
            "elbow_flex": 300,
        }
        self.calls = 0
        self.error = None

    def sync_read(self, register):
        self.calls += 1

        assert register == "Present_Current"

        if self.error is not None:
            raise self.error

        return dict(self.values)


class FakeRobot:
    robot_type = "so101_follower"

    def __init__(self):
        self.bus = FakeMotorBus()


def make_wrapper():
    robot = FakeRobot()

    wrapper = ThreadSafeRobot.__new__(ThreadSafeRobot)
    wrapper._robot = robot
    wrapper._lock = Lock()
    wrapper._hardware_failure = None

    return wrapper, robot


def test_motor_names_returns_immutable_ordered_tuple():
    wrapper, _ = make_wrapper()

    names = wrapper.motor_names

    assert names == (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
    )
    assert isinstance(names, tuple)


def test_read_motor_currents_returns_all_values():
    wrapper, robot = make_wrapper()

    result = wrapper.read_motor_currents()

    assert result == {
        "shoulder_pan": 100.0,
        "shoulder_lift": -200.0,
        "elbow_flex": 300.0,
    }
    assert robot.bus.calls == 1
    assert wrapper._hardware_failure is None


@pytest.mark.parametrize(
    "bad_values",
    [
        {"shoulder_pan": float("nan")},
        {"shoulder_pan": float("inf")},
        {"shoulder_pan": float("-inf")},
    ],
)
def test_non_finite_current_latches_hardware_failure(bad_values):
    wrapper, robot = make_wrapper()
    robot.bus.values.update(bad_values)

    with pytest.raises(RuntimeError, match="Non-finite motor current"):
        wrapper.read_motor_currents()

    assert wrapper._hardware_failure is not None


def test_missing_motor_current_latches_hardware_failure():
    wrapper, robot = make_wrapper()
    del robot.bus.values["elbow_flex"]

    with pytest.raises(RuntimeError, match="Missing motor current"):
        wrapper.read_motor_currents()

    assert wrapper._hardware_failure is not None


def test_bus_read_failure_latches_hardware_failure():
    wrapper, robot = make_wrapper()
    robot.bus.error = ConnectionError("simulated bus failure")

    with pytest.raises(ConnectionError, match="simulated bus failure"):
        wrapper.read_motor_currents()

    assert wrapper._hardware_failure is not None


def test_latched_hardware_failure_blocks_subsequent_reads():
    wrapper, robot = make_wrapper()

    robot.bus.error = ConnectionError("simulated bus failure")

    with pytest.raises(ConnectionError):
        wrapper.read_motor_currents()

    previous_calls = robot.bus.calls

    with pytest.raises(RuntimeError, match="Hardware failure latched"):
        wrapper.read_motor_currents()

    assert robot.bus.calls == previous_calls


def test_missing_motor_bus_returns_empty_names():
    wrapper, _ = make_wrapper()
    wrapper._robot.bus = None

    assert wrapper.motor_names == ()
