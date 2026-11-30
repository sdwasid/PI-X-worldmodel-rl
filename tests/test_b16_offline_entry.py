import pytest

from so101_residual.b16_offline_entry import B16OfflineEntry


class FakeGate:
    def __init__(self, ready=False):
        self.ready = ready

    def ready_for_review(self):
        return self.ready


class FakeRobot:
    def __init__(self):
        self.calls = []

    def send_action(self, action):
        self.calls.append(("send_action", action))

    def connect(self):
        self.calls.append(("connect", None))


@pytest.mark.parametrize("method", [
    "connect",
    "configure",
    "setup_motors",
    "enable_torque",
    "get_observation",
    "send_action",
    "send_action_checked",
    "disconnect",
])
def test_hardware_operations_blocked(method):
    robot = FakeRobot()
    entry = B16OfflineEntry(robot, FakeGate())

    with pytest.raises(PermissionError, match="B16_OFFLINE_BLOCKED"):
        getattr(entry, method)()

    assert robot.calls == []


@pytest.mark.parametrize("name", ["inner", "bus"])
def test_raw_access_blocked(name):
    entry = B16OfflineEntry(FakeRobot(), FakeGate())

    with pytest.raises(PermissionError, match="B16_OFFLINE_BLOCKED"):
        getattr(entry, name)


def test_underlying_robot_not_retained():
    robot = FakeRobot()
    entry = B16OfflineEntry(robot, FakeGate())

    assert not hasattr(entry, "_robot")
    assert not hasattr(entry, "__dict__")


def test_review_does_not_enable_hardware():
    robot = FakeRobot()
    gate = FakeGate(ready=True)
    entry = B16OfflineEntry(robot, gate)

    assert entry.ready_for_review() is True

    with pytest.raises(PermissionError):
        entry.enable_torque()

    assert robot.calls == []


def test_review_defaults_to_blocked():
    entry = B16OfflineEntry(FakeRobot(), FakeGate(False))

    assert entry.ready_for_review() is False
