import gymnasium as gym
import numpy as np
import torch

from gymnasium import spaces
from stable_baselines3 import PPO


class ResidualLearningSmokeEnv(gym.Env):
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

        self.state = np.zeros(2054, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.state[:] = 0.0

        return self.state.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        if action.shape != (6,):
            raise ValueError(f"Expected action shape (6,), got {action.shape}")

        # 简单二值 reward：
        # 第0维 PPO 动作为正 -> SUCCESS -> reward=1
        # 否则 FAILURE -> reward=0
        reward = float(action[0] > 0.0)

        # 每一步作为一个完整 episode，模拟最终任务奖励
        terminated = True
        truncated = False

        info = {
            "result": "SUCCESS" if reward == 1.0 else "FAILURE",
        }

        return (
            self.state.copy(),
            reward,
            terminated,
            truncated,
            info,
        )


env = ResidualLearningSmokeEnv()

model = PPO(
    "MlpPolicy",
    env,
    n_steps=32,
    batch_size=32,
    learning_rate=3e-4,
    seed=123,
    verbose=0,
    device="cpu",
)


def policy_vector():
    return torch.cat(
        [
            p.detach().cpu().flatten()
            for p in model.policy.parameters()
        ]
    )


before = policy_vector().clone()

print("===== PPO 2054 BINARY REWARD TRAIN START =====")

model.learn(total_timesteps=256)

after = policy_vector().clone()

delta = torch.max(torch.abs(after - before)).item()
changed = bool(not torch.equal(before, after))

print("observation_shape =", env.observation_space.shape)
print("action_shape      =", env.action_space.shape)
print("parameter_count   =", before.numel())
print("max_parameter_delta =", delta)
print("PARAMETERS_CHANGED =", changed)

assert env.observation_space.shape == (2054,)
assert env.action_space.shape == (6,)
assert changed
assert delta > 0.0

print("PPO 2054 BINARY REWARD LEARNING TEST PASSED")
