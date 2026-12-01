import pytest

from safe_dispatch import SafeDispatch, SafetyDispatchError


class MockRobot:
    def __init__(self):
        self.commands = []

    def send_action(self, action):
        self.commands.append(action)
        return action


LIMITS = {
    "load": 100,
    "current": 100,
    "temperature": 100,
}

NORMAL = {
    "load": 10,
    "current": 10,
    "temperature": 30,
}


@pytest.mark.parametrize(
    "status",
    [
        None,
        {},
        {"load": 200, "current": 10, "temperature": 30},
        {"load": 10, "current": 200, "temperature": 30},
        {"load": 10, "current": 10, "temperature": 200},
        {"load": float("nan"), "current": 10, "temperature": 30},
    ],
)
def test_unsafe_telemetry_blocks_dispatch(status):
    robot = MockRobot()
    sender = SafeDispatch(robot, lambda: status, LIMITS)

    with pytest.raises(SafetyDispatchError):
        sender.send_action({"gripper.pos": 50})

    assert robot.commands == []
    assert sender.fault_latched

    with pytest.raises(SafetyDispatchError):
        sender.send_action_checked({"gripper.pos": 50})

    assert robot.commands == []


def test_normal_mock_dispatch():
    robot = MockRobot()
    sender = SafeDispatch(robot, lambda: NORMAL, LIMITS)

    sender.send_action({"gripper.pos": 50})

    assert len(robot.commands) == 1


def test_missing_limits():
    robot = MockRobot()

    sender = SafeDispatch(
        robot,
        lambda: NORMAL,
        {"load": 100},
    )

    with pytest.raises(SafetyDispatchError):
        sender.send_action({"gripper.pos": 50})

    assert robot.commands == []
    assert sender.fault_latched


def test_telemetry_exception_latches_fault():
    robot = MockRobot()

    def failed_reader():
        raise RuntimeError("Communication failure")

    sender = SafeDispatch(robot, failed_reader, LIMITS)

    with pytest.raises(RuntimeError):
        sender.send_action({"gripper.pos": 50})

    assert sender.fault_latched
    assert robot.commands == []


def test_checked_entry_uses_same_guard():
    robot = MockRobot()
    sender = SafeDispatch(robot, lambda: None, LIMITS)

    with pytest.raises(SafetyDispatchError):
        sender.send_action_checked({"gripper.pos": 50})

    assert robot.commands == []


def test_normal_checked_dispatch():
    robot = MockRobot()
    sender = SafeDispatch(robot, lambda: NORMAL, LIMITS)

    sender.send_action_checked({"gripper.pos": 50})

    assert len(robot.commands) == 1
    assert not sender.fault_latched


def test_fault_latch_blocks_recovery():
    robot = MockRobot()
    states = iter([None, NORMAL])

    sender = SafeDispatch(
        robot,
        lambda: next(states),
        LIMITS,
    )

    with pytest.raises(SafetyDispatchError):
        sender.send_action({"gripper.pos": 50})

    with pytest.raises(SafetyDispatchError):
        sender.send_action({"gripper.pos": 50})

    assert robot.commands == []
    assert sender.fault_latched


def test_dispatch_exception_latches_fault():
    class FailingRobot:
        def __init__(self):
            self.calls = 0

        def send_action(self, action):
            self.calls += 1
            raise RuntimeError("Mock dispatch failure")

    robot = FailingRobot()
    sender = SafeDispatch(robot, lambda: NORMAL, LIMITS)

    with pytest.raises(RuntimeError):
        sender.send_action({"gripper.pos": 50})

    assert sender.fault_latched
    assert robot.calls == 1

    with pytest.raises(SafetyDispatchError):
        sender.send_action_checked({"gripper.pos": 50})

    assert robot.calls == 1


def test_negative_limit_rejected():
    robot = MockRobot()
    limits = dict(LIMITS)
    limits["current"] = -1

    sender = SafeDispatch(robot, lambda: NORMAL, limits)

    with pytest.raises(SafetyDispatchError):
        sender.send_action({"gripper.pos": 50})

    assert robot.commands == []
