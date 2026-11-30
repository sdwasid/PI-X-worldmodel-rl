import pytest

from so101_residual.b15_offline_wrapper import B15OfflineWrapper


class FakeRobot:
    def __init__(self):
        self.calls = []

    def connect(self):
        self.calls.append("connect")

    def enable_torque(self):
        self.calls.append("enable_torque")

    def configure(self):
        self.calls.append("configure")

    def setup_motors(self):
        self.calls.append("setup_motors")

    def send_action(self, action):
        self.calls.append("send_action")


class FakeGate:
    def ready_for_review(self):
        return True


@pytest.mark.parametrize(
    "method,args",
    [
        ("connect", ()),
        ("enable_torque", ()),
        ("configure", ()),
        ("setup_motors", ()),
        ("send_action", ({"joint": 0.0},)),
        ("send_action_checked", ({"joint": 0.0},)),
    ],
)
def test_offline_boundary_blocks_all_calls(
    monkeypatch, method, args
):
    monkeypatch.setenv("SO101_HARDWARE_APPROVED", "1")

    robot = FakeRobot()
    wrapper = B15OfflineWrapper(robot, FakeGate())

    with pytest.raises(PermissionError, match="B1.5_BLOCKED"):
        getattr(wrapper, method)(*args)

    assert robot.calls == []


def test_unapproved_boundary_blocks_dispatch(monkeypatch):
    monkeypatch.delenv(
        "SO101_HARDWARE_APPROVED", raising=False
    )

    robot = FakeRobot()
    wrapper = B15OfflineWrapper(robot, FakeGate())

    with pytest.raises(PermissionError):
        wrapper.send_action({"joint": 0.0})

    assert robot.calls == []
