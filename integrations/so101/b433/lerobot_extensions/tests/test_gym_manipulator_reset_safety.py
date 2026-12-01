import numpy as np
import pytest

from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.rl.gym_manipulator import reset_follower_position


MOTORS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

INITIAL = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -10.0,
    "elbow_flex.pos": 20.0,
    "wrist_flex.pos": 30.0,
    "wrist_roll.pos": 40.0,
    "gripper.pos": 55.0,
}


class FakeRobot:
    robot_type = "so101_follower"
    is_connected = True

    def __init__(self):
        self.action_features = {name: float for name in MOTORS}
        self.observation_features = self.action_features.copy()
        self.observations = INITIAL.copy()
        self.sent_actions = []

    def get_observation(self):
        return self.observations.copy()

    def send_action(self, action):
        self.sent_actions.append(action.copy())
        return action


def make_wrapper(monkeypatch=None):
    robot = FakeRobot()
    wrapper = ThreadSafeRobot(robot)
    return wrapper, robot


def capture_dispatch(wrapper, monkeypatch, fail_at=None):
    calls = []

    def fake_send_action(action):
        calls.append(action.copy())
        if fail_at is not None and len(calls) == fail_at:
            raise RuntimeError("simulated dispatch failure")
        return action

    monkeypatch.setattr(wrapper, "send_action", fake_send_action)
    return calls


def test_raw_robot_is_rejected(monkeypatch):
    monkeypatch.delenv("SO101_HARDWARE_APPROVED", raising=False)
    robot = FakeRobot()

    with pytest.raises(RuntimeError, match="ThreadSafeRobot"):
        reset_follower_position(robot, np.zeros(5))

    assert robot.sent_actions == []


def test_five_joint_reset_preserves_gripper(monkeypatch):
    wrapper, robot = make_wrapper()
    calls = capture_dispatch(wrapper, monkeypatch)

    target = np.array([10, -20, 30, 40, 50], dtype=float)

    reset_follower_position(wrapper, target)

    assert len(calls) == 50
    assert calls[0]["gripper.pos"] == 55.0
    assert calls[-1]["gripper.pos"] == 55.0
    assert calls[-1]["shoulder_pan.pos"] == 10.0
    assert robot.sent_actions == []


def test_six_joint_reset_uses_explicit_gripper_target(monkeypatch):
    wrapper, _ = make_wrapper()
    calls = capture_dispatch(wrapper, monkeypatch)

    target = np.array([10, -20, 30, 40, 50, 70], dtype=float)

    reset_follower_position(wrapper, target)

    assert len(calls) == 50
    assert calls[-1]["gripper.pos"] == 70.0


@pytest.mark.parametrize(
    "target",
    [
        np.zeros(4),
        np.zeros(7),
        np.array([[0, 0, 0, 0, 0]]),
        np.array([0, 0, np.nan, 0, 0]),
        np.array([0, 0, np.inf, 0, 0]),
        np.array([0, 0, 0, 0, 0, 101]),
        np.array([0, 0, 0, 0, 0, -1]),
    ],
)
def test_invalid_reset_targets_are_rejected(target, monkeypatch):
    wrapper, _ = make_wrapper()
    calls = capture_dispatch(wrapper, monkeypatch)

    with pytest.raises((ValueError, RuntimeError)):
        reset_follower_position(wrapper, target)

    assert calls == []


def test_unauthorized_reset_is_blocked(monkeypatch):
    monkeypatch.delenv("SO101_HARDWARE_APPROVED", raising=False)

    wrapper, robot = make_wrapper()

    with pytest.raises(RuntimeError, match="hardware dispatch disabled"):
        reset_follower_position(wrapper, np.zeros(5))

    assert robot.sent_actions == []


def test_dispatch_failure_stops_remaining_trajectory(monkeypatch):
    wrapper, _ = make_wrapper()
    calls = capture_dispatch(wrapper, monkeypatch, fail_at=3)

    with pytest.raises(RuntimeError, match="simulated dispatch failure"):
        reset_follower_position(wrapper, np.zeros(5))

    assert len(calls) == 3


def test_disconnected_robot_is_rejected(monkeypatch):
    wrapper, robot = make_wrapper()
    robot.is_connected = False
    calls = capture_dispatch(wrapper, monkeypatch)

    with pytest.raises(RuntimeError, match="disconnected"):
        reset_follower_position(wrapper, np.zeros(5))

    assert calls == []


def test_missing_observation_is_rejected(monkeypatch):
    wrapper, robot = make_wrapper()
    robot.observations.pop("wrist_roll.pos")

    calls = capture_dispatch(wrapper, monkeypatch)

    with pytest.raises(RuntimeError, match="Missing reset observation"):
        reset_follower_position(wrapper, np.zeros(5))

    assert calls == []


@pytest.mark.parametrize(
    "config_type",
    ["so100_follower", "so101_follower"],
)
def test_supported_robot_config_types_allow_reset(
    config_type, monkeypatch
):
    from types import SimpleNamespace

    wrapper, robot = make_wrapper()
    robot.config = SimpleNamespace(type=config_type)

    calls = capture_dispatch(wrapper, monkeypatch)

    reset_follower_position(wrapper, np.zeros(5))

    assert len(calls) == 50


def test_unsupported_robot_config_type_is_rejected(monkeypatch):
    from types import SimpleNamespace

    wrapper, robot = make_wrapper()
    robot.config = SimpleNamespace(type="unsupported_robot")

    calls = capture_dispatch(wrapper, monkeypatch)

    with pytest.raises(RuntimeError, match="SO100/SO101"):
        reset_follower_position(wrapper, np.zeros(5))

    assert calls == []
