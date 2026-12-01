import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO


class Obs2054SmokeEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-1e6,
            high=1e6,
            shape=(2054,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = np.zeros(2054, dtype=np.float32)
        return obs, {}

    def step(self, action):
        obs = np.zeros(2054, dtype=np.float32)
        reward = 0.0
        terminated = False
        truncated = False
        return obs, reward, terminated, truncated, {}


env = Obs2054SmokeEnv()

model = PPO(
    "MlpPolicy",
    env,
    device="cpu",
    n_steps=8,
    batch_size=8,
    verbose=0,
)

obs, _ = env.reset()

action, _ = model.predict(
    obs,
    deterministic=True,
)

print("observation_space =", model.observation_space)
print("action_space      =", model.action_space)
print("input shape       =", obs.shape)
print("PPO output        =", action)
print("output shape      =", action.shape)

model.save("outputs/residual_ppo_obs2054_smoke")

print("PPO 2054 SMOKE SAVED")
