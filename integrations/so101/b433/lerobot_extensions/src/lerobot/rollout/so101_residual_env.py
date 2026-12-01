import numpy as np
import gymnasium as gym
from gymnasium import spaces

from lerobot.rollout.residual_control import (
    RESIDUAL_LIMITS,
    apply_residual,
)
from lerobot.rollout.residual_observation import (
    build_residual_observation,
)


class SO101ResidualEnv(gym.Env):
    """
    Residual PPO environment interface.

    Safety rule:
    This class does NOT send actions to the robot.
    It only prepares observations and computes residual candidates.
    """

    metadata = {}

    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(2054,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

    def build_observation(self, raw_obs):
        obs = build_residual_observation(raw_obs)

        if obs.shape != (2054,):
            raise ValueError(
                f"Expected residual observation shape (2054,), got {obs.shape}"
            )

        if not np.isfinite(obs).all():
            raise ValueError("Residual observation contains NaN or Inf")

        return obs.astype(np.float32)

    def build_candidate_residual(self, normalized_action):
        normalized_action = np.asarray(
            normalized_action,
            dtype=np.float32,
        )

        if normalized_action.shape != (6,):
            raise ValueError(
                f"Expected PPO action shape (6,), got {normalized_action.shape}"
            )

        if not np.isfinite(normalized_action).all():
            raise ValueError(
                "PPO action contains NaN or Inf"
            )

        normalized_action = np.clip(
            normalized_action,
            -1.0,
            1.0,
        )

        return normalized_action * RESIDUAL_LIMITS

    def preview_action(self, act_action, normalized_action):
        """
        Compute final action through the existing safety gate.

        Does NOT send anything to the robot.
        """
        candidate_residual = self.build_candidate_residual(
            normalized_action
        )

        final_action, active_residual = apply_residual(
            act_action,
            candidate_residual,
        )

        return (
            np.asarray(final_action, dtype=np.float32),
            np.asarray(active_residual, dtype=np.float32),
            np.asarray(candidate_residual, dtype=np.float32),
        )
