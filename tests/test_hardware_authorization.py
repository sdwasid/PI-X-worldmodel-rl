import pytest

from lerobot.rollout.hardware_gate import (
    send_action_checked_with_approval,
)


class RecordingRobotWrapper:
    def __init__(self):
        self.calls = []
        self.result = {"dispatch": "mock-success"}

    def send_action_checked(self, action):
        self.calls.append(action)
        return self.result


@pytest.mark.parametrize("approval", [None, "", "0", "true"])
def test_dispatch_rejected_without_exact_approval(monkeypatch, approval):
    if approval is None:
        monkeypatch.delenv("SO101_HARDWARE_APPROVED", raising=False)
    else:
        monkeypatch.setenv("SO101_HARDWARE_APPROVED", approval)

    robot = RecordingRobotWrapper()
    action = {"joint_1.pos": 0.0}

    with pytest.raises(
        RuntimeError,
        match="SO101 safety gate: hardware dispatch disabled",
    ):
        send_action_checked_with_approval(robot, action)

    assert robot.calls == []


def test_dispatch_allowed_only_with_explicit_approval(monkeypatch):
    monkeypatch.setenv("SO101_HARDWARE_APPROVED", "1")

    robot = RecordingRobotWrapper()
    action = {"joint_1.pos": 0.0}

    result = send_action_checked_with_approval(robot, action)

    assert result == robot.result
    assert len(robot.calls) == 1
    assert robot.calls[0] is action
