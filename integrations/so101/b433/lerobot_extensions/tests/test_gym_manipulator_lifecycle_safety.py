from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot.rl import gym_manipulator as gm


class FakeRobot:
    robot_type = "so101_follower"

    def __init__(self, connect_error=None, disconnect_error=None):
        self.config = SimpleNamespace(type="so101_follower")
        self.bus = SimpleNamespace(
            motors={"shoulder_pan": float}
        )
        self.cameras = {}

        self.connected = False
        self.connect_error = connect_error
        self.disconnect_error = disconnect_error

        self.connect_calls = 0
        self.disconnect_calls = 0

    @property
    def is_connected(self):
        return self.connected

    def connect(self):
        self.connect_calls += 1

        if self.connect_error:
            # Simulate partial resource acquisition.
            self.connected = False
            raise self.connect_error

        self.connected = True

    def disconnect(self):
        self.disconnect_calls += 1

        if self.disconnect_error:
            raise self.disconnect_error

        self.connected = False


class FakeTeleop:
    def __init__(self, connect_error=None, disconnect_error=None):
        self.connected = False
        self.connect_error = connect_error
        self.disconnect_error = disconnect_error
        self.connect_calls = 0
        self.disconnect_calls = 0

    @property
    def is_connected(self):
        return self.connected

    def connect(self):
        self.connect_calls += 1

        if self.connect_error:
            # Simulate partially acquired resources.
            self.connected = False
            raise self.connect_error

        self.connected = True

    def disconnect(self):
        self.disconnect_calls += 1

        if self.disconnect_error:
            raise self.disconnect_error

        self.connected = False


@pytest.fixture
def no_space_setup(monkeypatch):
    monkeypatch.setattr(
        gm.RobotEnv,
        "_setup_spaces",
        lambda self: None,
    )


def make_env(robot):
    return gm.RobotEnv(
        robot=robot,
        use_gripper=False,
        display_cameras=False,
    )


def test_robot_connect_failure_triggers_cleanup(no_space_setup):
    robot = FakeRobot(
        connect_error=RuntimeError("robot connect failed")
    )

    with pytest.raises(RuntimeError, match="robot connect failed"):
        make_env(robot)

    assert robot.connect_calls == 1
    assert robot.disconnect_calls == 1


def test_setup_spaces_failure_disconnects_robot(no_space_setup, monkeypatch):
    robot = FakeRobot()

    def fail_setup(self):
        raise RuntimeError("space initialization failed")

    monkeypatch.setattr(gm.RobotEnv, "_setup_spaces", fail_setup)

    with pytest.raises(RuntimeError, match="space initialization failed"):
        make_env(robot)

    assert robot.connected is False
    assert robot.disconnect_calls == 1


def test_cleanup_failure_preserves_original_exception(no_space_setup):
    robot = FakeRobot(
        disconnect_error=OSError("cleanup failed")
    )

    with pytest.raises(RuntimeError, match="robot connect failed") as exc:
        robot.connect_error = RuntimeError("robot connect failed")
        make_env(robot)

    notes = getattr(exc.value, "__notes__", [])
    assert any("cleanup failed" in note for note in notes)


def test_close_cleans_residual_camera_state(no_space_setup):
    robot = FakeRobot()
    env = make_env(robot)

    # Simulate residual resources with aggregate connection False.
    robot.connected = False

    env.close()

    assert robot.disconnect_calls == 1


def test_close_is_idempotent(no_space_setup):
    robot = FakeRobot()
    env = make_env(robot)

    env.close()
    env.close()

    assert robot.disconnect_calls == 1
    assert env._closed is True


def test_close_can_retry_after_disconnect_failure(no_space_setup):
    robot = FakeRobot()
    env = make_env(robot)

    robot.disconnect_error = OSError("first cleanup failed")

    with pytest.raises(OSError, match="first cleanup failed"):
        env.close()

    assert env._closed is False

    robot.disconnect_error = None
    env.close()

    assert env._closed is True
    assert robot.disconnect_calls == 2


def make_factory_config():
    return SimpleNamespace(
        name="real_robot",
        robot=object(),
        teleop=object(),
        processor=SimpleNamespace(
            gripper=None,
            observation=None,
            reset=None,
        ),
    )


def patch_factory(monkeypatch, teleop, env_constructor=None):
    monkeypatch.setattr(
        gm,
        "make_robot_from_config",
        lambda cfg: FakeRobot(),
    )

    monkeypatch.setattr(
        gm,
        "make_teleoperator_from_config",
        lambda cfg: teleop,
    )

    if env_constructor is not None:
        monkeypatch.setattr(gm, "RobotEnv", env_constructor)


def test_teleop_partial_connect_failure_triggers_cleanup(monkeypatch):
    teleop = FakeTeleop(
        connect_error=RuntimeError("teleop connect failed")
    )

    patch_factory(monkeypatch, teleop)

    with pytest.raises(RuntimeError, match="teleop connect failed"):
        gm.make_robot_env(make_factory_config())

    assert teleop.disconnect_calls == 1


def test_robot_env_failure_cleans_teleop(monkeypatch):
    teleop = FakeTeleop()

    def fail_env(**kwargs):
        raise RuntimeError("environment construction failed")

    patch_factory(monkeypatch, teleop, fail_env)

    with pytest.raises(
        RuntimeError,
        match="environment construction failed",
    ):
        gm.make_robot_env(make_factory_config())

    assert teleop.connect_calls == 1
    assert teleop.disconnect_calls == 1


def test_teleop_cleanup_failure_preserves_connect_error(monkeypatch):
    teleop = FakeTeleop(
        connect_error=RuntimeError("teleop original failure"),
        disconnect_error=OSError("teleop cleanup failure"),
    )

    patch_factory(monkeypatch, teleop)

    with pytest.raises(
        RuntimeError,
        match="teleop original failure",
    ) as exc:
        gm.make_robot_env(make_factory_config())

    notes = getattr(exc.value, "__notes__", [])
    assert any("teleop cleanup failure" in note for note in notes)
