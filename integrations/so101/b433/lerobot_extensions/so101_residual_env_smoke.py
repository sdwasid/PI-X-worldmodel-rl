import numpy as np
import gymnasium as gym
from gymnasium import spaces

from lerobot.rollout.residual_control import apply_residual


class SO101ResidualEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-200.0,
            high=200.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.state = np.zeros(6, dtype=np.float32)
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state[:] = 0.0
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        act75_action = np.array(
            [-15.8, -82.0, 39.8, 94.8, 10.4, 51.5],
            dtype=np.float32,
        )

        residual_limits = np.array(
            [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
            dtype=np.float32,
        )

        candidate_residual = action * residual_limits

        final_action, active_residual = apply_residual(
            act75_action,
            candidate_residual,
        )

        self.steps += 1

        reward = 0.0
        terminated = self.steps >= 5
        truncated = False

        info = {
            "active_residual": active_residual,
            "final_action": final_action,
        }

        return (
            self.state.copy(),
            reward,
            terminated,
            truncated,
            info,
        )


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = SO101ResidualEnv()
    check_env(env)

    obs, _ = env.reset()

    action = np.array(
        [0.2, -1.0, 0.5, 0.25, -0.1, 0.2],
        dtype=np.float32,
    )

    obs, reward, terminated, truncated, info = env.step(action)

    print("active_residual =", info["active_residual"])
    print("final_action =", info["final_action"])
    print("SO101 RESIDUAL ENV SMOKE TEST PASSED")
