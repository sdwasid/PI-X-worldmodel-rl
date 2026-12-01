import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO


class ResidualBanditEnv(gym.Env):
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

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.target.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        error = action - self.target

        # 每一步立刻评价 residual 好坏
        reward = -float(np.sum(error ** 2))

        # 单步 episode，最简单的 PPO 学习验证
        terminated = True
        truncated = False

        return (
            self.target.copy(),
            reward,
            terminated,
            truncated,
            {"error": error},
        )


env = ResidualBanditEnv()

model = PPO(
    "MlpPolicy",
    env,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    learning_rate=1e-4,
    gamma=0.0,
    gae_lambda=1.0,
    ent_coef=0.0,
    policy_kwargs={"log_std_init": -2.0},
    seed=42,
    verbose=0,
    device="cpu",
)

obs, _ = env.reset()

before, _ = model.predict(
    obs,
    deterministic=True,
)

before_error = float(
    np.mean((before - env.target) ** 2)
)

print("===== BEFORE =====")
print("target =", env.target)
print("before =", before)
print("before_error =", before_error)

print("\n===== TRAIN =====")

model.learn(total_timesteps=20000)

obs, _ = env.reset()

after, _ = model.predict(
    obs,
    deterministic=True,
)

after_error = float(
    np.mean((after - env.target) ** 2)
)

print("\n===== AFTER =====")
print("target =", env.target)
print("after =", after)
print("after_error =", after_error)

print(
    "learning_improved =",
    after_error < before_error,
)

print(
    "error_reduction_ratio =",
    after_error / before_error,
)

print("PPO LEARNING SMOKE V2 FINISHED")
