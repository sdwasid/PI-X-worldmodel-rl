import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO


class ResidualLearningEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.target = np.array(
            [0.3, -0.5, 0.2, 0.1, -0.2, 0.4],
            dtype=np.float32,
        )

        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        obs = self.target.copy()

        return obs, {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        error = action - self.target

        reward = -float(np.mean(error ** 2))

        self.steps += 1

        terminated = self.steps >= 8
        truncated = False

        obs = self.target.copy()

        info = {
            "error": error,
        }

        return obs, reward, terminated, truncated, info


env = ResidualLearningEnv()

model = PPO(
    "MlpPolicy",
    env,
    n_steps=32,
    batch_size=32,
    learning_rate=3e-4,
    verbose=1,
    device="cpu",
)

print("===== BEFORE TRAIN =====")

obs, _ = env.reset()

before, _ = model.predict(
    obs,
    deterministic=True,
)

print("target =", env.target)
print("before =", before)

print("\n===== TRAIN =====")

model.learn(
    total_timesteps=5000,
)

print("\n===== AFTER TRAIN =====")

obs, _ = env.reset()

after, _ = model.predict(
    obs,
    deterministic=True,
)

print("target =", env.target)
print("after =", after)

before_error = np.mean((before - env.target) ** 2)
after_error = np.mean((after - env.target) ** 2)

print("before_error =", before_error)
print("after_error =", after_error)

print(
    "learning_improved =",
    bool(after_error < before_error),
)

print("PPO LEARNING SMOKE TEST FINISHED")
