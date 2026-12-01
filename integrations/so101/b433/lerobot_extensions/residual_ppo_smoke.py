import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


RESIDUAL_SCALE = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float32,
)

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


class ResidualSmokeEnv(gym.Env):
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

        self.target = np.zeros(6, dtype=np.float32)
        self.step_count = 0
        self.max_steps = 16

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.target = self.np_random.uniform(
            low=-0.5,
            high=0.5,
            size=6,
        ).astype(np.float32)

        self.step_count = 0

        return self.target.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        error = action - self.target
        reward = -float(np.mean(error ** 2))

        self.step_count += 1

        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "normalized_action": action.copy(),
            "physical_residual": action * RESIDUAL_SCALE,
        }

        return (
            self.target.copy(),
            reward,
            terminated,
            truncated,
            info,
        )


env = ResidualSmokeEnv()

print("===== CHECK ENV =====")
check_env(env, warn=True)

print("\n===== RESIDUAL LIMITS =====")
for name, limit in zip(JOINT_NAMES, RESIDUAL_SCALE):
    print(f"{name:15s} +/- {limit:.3f}")

print("\n===== PPO TRAINING =====")

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=64,
    batch_size=32,
    verbose=1,
    device="cpu",
)

model.learn(total_timesteps=3000)

obs, _ = env.reset(seed=123)
action, _ = model.predict(obs, deterministic=True)

physical_residual = action * RESIDUAL_SCALE

print("\n===== SMOKE TEST RESULT =====")
print("observation:", obs)
print("ppo_action:", action)
print("physical_residual:", physical_residual)

print("\n===== SAFETY CHECK =====")

safe = np.all(np.abs(physical_residual) <= RESIDUAL_SCALE + 1e-6)

print("within_limits:", safe)

if not safe:
    raise RuntimeError("Residual action exceeded safety limits")

model.save(
    "/home/pc-workzl/Downloads/lerobot061-src/outputs/residual_ppo_smoke"
)

print("PPO SMOKE TEST PASSED")
