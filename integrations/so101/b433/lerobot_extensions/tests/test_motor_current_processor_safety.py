import pytest
import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.configs.types import FeatureType
from lerobot.rl.joint_observations_processor import MotorCurrentProcessorStep
from lerobot.utils.constants import OBS_STATE


class FakeRobot:
    def __init__(self, names, currents):
        self.motor_names = names
        self.currents = currents
        self.read_calls = 0

    def read_motor_currents(self):
        self.read_calls += 1
        return self.currents


def make_features():
    return {
        PipelineFeatureType.OBSERVATION: {
            OBS_STATE: PolicyFeature(
                type=FeatureType.STATE,
                shape=(3,),
            )
        },
        PipelineFeatureType.ACTION: {},
    }


def test_current_values_follow_motor_names():
    robot = FakeRobot(
        ("joint_a", "joint_b"),
        {"joint_b": 20.0, "joint_a": 10.0},
    )
    processor = MotorCurrentProcessorStep(robot=robot)

    observation = {
        OBS_STATE: torch.tensor([[1.0, 2.0, 3.0]])
    }

    result = processor.observation(observation)

    expected = torch.tensor(
        [[1.0, 2.0, 3.0, 10.0, 20.0]]
    )

    torch.testing.assert_close(result[OBS_STATE], expected)


def test_original_observation_is_not_modified():
    robot = FakeRobot(
        ("joint_a",),
        {"joint_a": 10.0},
    )
    processor = MotorCurrentProcessorStep(robot=robot)

    original_state = torch.tensor([[1.0, 2.0]])
    observation = {OBS_STATE: original_state}

    result = processor.observation(observation)

    assert result is not observation
    assert observation[OBS_STATE] is original_state

    torch.testing.assert_close(
        original_state,
        torch.tensor([[1.0, 2.0]]),
    )


def test_missing_robot_is_rejected():
    processor = MotorCurrentProcessorStep(robot=None)

    with pytest.raises(ValueError, match="Robot is not set"):
        processor.observation({OBS_STATE: torch.zeros(1, 3)})


def test_missing_motor_metadata_is_rejected():
    robot = FakeRobot((), {})
    processor = MotorCurrentProcessorStep(robot=robot)

    with pytest.raises(RuntimeError, match="motor metadata"):
        processor.observation({OBS_STATE: torch.zeros(1, 3)})


def test_incomplete_current_feedback_is_rejected():
    robot = FakeRobot(
        ("joint_a", "joint_b"),
        {"joint_a": 10.0},
    )
    processor = MotorCurrentProcessorStep(robot=robot)

    with pytest.raises(RuntimeError, match="Incomplete"):
        processor.observation({OBS_STATE: torch.zeros(1, 3)})


def test_current_read_failure_propagates():
    class FailedRobot(FakeRobot):
        def read_motor_currents(self):
            raise ConnectionError("offline test failure")

    robot = FailedRobot(("joint_a",), {})
    processor = MotorCurrentProcessorStep(robot=robot)

    with pytest.raises(ConnectionError):
        processor.observation({OBS_STATE: torch.zeros(1, 3)})


def test_feature_dimension_matches_motor_count():
    robot = FakeRobot(
        ("joint_a", "joint_b", "joint_c"),
        {},
    )
    processor = MotorCurrentProcessorStep(robot=robot)

    features = make_features()
    result = processor.transform_features(features)

    assert result[PipelineFeatureType.OBSERVATION][OBS_STATE].shape == (6,)


def test_feature_dimensions_remain_unchanged_without_motors():
    robot = FakeRobot((), {})
    processor = MotorCurrentProcessorStep(robot=robot)

    features = make_features()
    processor.transform_features(features)

    assert features[PipelineFeatureType.OBSERVATION][OBS_STATE].shape == (3,)


def test_current_reading_occurs_once():
    robot = FakeRobot(
        ("joint_a",),
        {"joint_a": 15.0},
    )
    processor = MotorCurrentProcessorStep(robot=robot)

    processor.observation({OBS_STATE: torch.zeros(1, 3)})

    assert robot.read_calls == 1
