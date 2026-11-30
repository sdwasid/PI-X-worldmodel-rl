import time
import pytest

from so101_residual.b15_offline_wrapper import B15OfflineWrapper
from so101_residual.first_enable_gate import FirstEnableGate


class FakeRobot:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append(name)
            raise AssertionError("Underlying robot must not be called")
        return record


def make_gate():
    return FirstEnableGate(
        expected_joints=("joint1", "joint2"),
        joint_limits={
            "joint1": (-90.0, 90.0),
            "joint2": (-90.0, 90.0),
        },
        max_feedback_age_s=5.0,
    )


def test_default_blocked():
    robot = FakeRobot()
    wrapper = B15OfflineWrapper(robot, make_gate())

    assert wrapper.ready_for_review() is False

    with pytest.raises(PermissionError):
        wrapper.connect()

    with pytest.raises(PermissionError):
        wrapper.enable_torque()

    with pytest.raises(PermissionError):
        wrapper.send_action({"joint1": 0.0})

    assert robot.calls == []


def test_review_ready_still_blocks_hardware():
    robot = FakeRobot()
    gate = make_gate()

    positions = {
        "joint1": 0.0,
        "joint2": 0.0,
    }

    gate.validate_positions(positions, observed_at=time.monotonic())
    gate.sync_target(positions)
    gate.verify_sync(positions, observed_at=time.monotonic())

    wrapper = B15OfflineWrapper(robot, gate)

    assert wrapper.ready_for_review() is True

    for method in (
        wrapper.connect,
        wrapper.enable_torque,
        wrapper.configure,
        wrapper.setup_motors,
        wrapper.get_observation,
    ):
        with pytest.raises(PermissionError):
            method()

    with pytest.raises(PermissionError):
        wrapper.send_action(positions)

    with pytest.raises(PermissionError):
        wrapper.send_action_checked(positions)

    with pytest.raises(PermissionError):
        _ = wrapper.inner

    assert robot.calls == []


def test_environment_flag_does_not_authorize(monkeypatch):
    monkeypatch.setenv("SO101_HARDWARE_APPROVED", "1")

    robot = FakeRobot()
    wrapper = B15OfflineWrapper(robot, make_gate())

    with pytest.raises(PermissionError):
        wrapper.connect()

    with pytest.raises(PermissionError):
        wrapper.enable_torque()

    assert robot.calls == []
