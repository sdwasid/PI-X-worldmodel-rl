import os
import sys
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

ENV_DIR = ROOT / "outputs/b394_mujoco/b394_2_rl_env"
REWARD_DIR = ROOT / "outputs/b394_mujoco/b394_3_reward_validation"
OUT = ROOT / "outputs/b394_mujoco/b394_4_ppo_training"

sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(REWARD_DIR))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v2 import compute_reward_v2


class RewardV3Wrapper(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)

        self.reference_pos = None
        self.reference_R = None

        self.max_slip_mm = 0.0
        self.max_rotation_deg = 0.0

        self.collision_frames = 0
        self.hold_good = 0
        self.hold_count = 0

    def reset(self, **kwargs):
        self.reference_pos = None
        self.reference_R = None

        self.max_slip_mm = 0.0
        self.max_rotation_deg = 0.0

        self.collision_frames = 0
        self.hold_good = 0
        self.hold_count = 0

        return self.env.reset(**kwargs)

    def relative_pose(self):
        d = self.env.data

        gp = d.xpos[self.env.gripper_body].copy()
        op = d.xpos[self.env.object_body].copy()

        gR = d.xmat[
            self.env.gripper_body
        ].reshape(3, 3).copy()

        oR = d.xmat[
            self.env.object_body
        ].reshape(3, 3).copy()

        return gR.T @ (op - gp), gR.T @ oR

    def step(self, action):

        obs, _, terminated, truncated, info = (
            self.env.step(action)
        )

        step_index = info["step_index"]

        reward, phase = compute_reward_v2(
            step_index=step_index,
            total_steps=1400,
            object_dz_mm=info["object_dz_mm"],
            clearance_mm=info["clearance_mm"],
            dual_contact=info["dual_contact"],
            table_free=info["table_free"],
            unexpected_contacts=info["unexpected_contacts"],
            action=action,
        )

        if info["unexpected_contacts"] > 0:
            self.collision_frames += 1

        if phase == "hold":

            self.hold_count += 1

            pos, R = self.relative_pose()

            if self.reference_pos is None:
                self.reference_pos = pos.copy()
                self.reference_R = R.copy()

            slip_mm = float(
                np.linalg.norm(
                    pos - self.reference_pos
                ) * 1000.0
            )

            relative_R = self.reference_R.T @ R

            c = np.clip(
                (np.trace(relative_R) - 1) / 2,
                -1.0,
                1.0,
            )

            rotation_deg = float(
                np.degrees(np.arccos(c))
            )

            self.max_slip_mm = max(
                self.max_slip_mm,
                slip_mm,
            )

            self.max_rotation_deg = max(
                self.max_rotation_deg,
                rotation_deg,
            )

            # Additional slip penalty.
            reward -= 0.1 * max(
                0.0,
                slip_mm - 0.5,
            )

            reward -= 0.05 * max(
                0.0,
                rotation_deg - 1.0,
            )

            good = (
                info["dual_contact"]
                and info["table_free"]
                and info["object_dz_mm"] >= 10.0
                and info["clearance_mm"] >= 5.0
                and info["unexpected_contacts"] == 0
                and slip_mm <= 1.0
                and rotation_deg <= 2.0
            )

            self.hold_good += int(good)

        if terminated or truncated:

            hold_ratio = (
                self.hold_good / self.hold_count
                if self.hold_count else 0.0
            )

            screen_pass = (
                hold_ratio >= 0.99
                and self.collision_frames == 0
                and self.max_slip_mm <= 1.0
                and self.max_rotation_deg <= 2.0
            )

            info["episode_screen_pass"] = bool(
                screen_pass
            )

            info["hold_success_ratio"] = float(
                hold_ratio
            )

            info["collision_frames"] = int(
                self.collision_frames
            )

            info["max_slip_mm"] = float(
                self.max_slip_mm
            )

            info["max_rotation_deg"] = float(
                self.max_rotation_deg
            )

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )


def make_env():
    return Monitor(
        RewardV3Wrapper(
            SO101MuJoCoResidualEnv()
        )
    )


print("=" * 70)
print("B394.4.1 MUJOCO RESIDUAL PPO TRAINING")
print("=" * 70)

env = make_env()

check_env(
    env,
    warn=True,
    skip_render_check=True,
)

# Verify zero-residual baseline before training.
obs, _ = env.reset(seed=42)

baseline_reward = 0.0

for step in range(1400):

    action = np.zeros(
        6,
        dtype=np.float32,
    )

    obs, reward, terminated, truncated, info = (
        env.step(action)
    )

    baseline_reward += reward

    if terminated or truncated:
        break

baseline_pass = info.get(
    "episode_screen_pass",
    False,
)

print("BASELINE_REWARD_V3:", round(baseline_reward, 6))
print("BASELINE_SCREEN_PASS:", baseline_pass)
print("BASELINE_COLLISION_FRAMES:", info["collision_frames"])
print("BASELINE_MAX_SLIP_MM:", info["max_slip_mm"])
print("BASELINE_MAX_ROTATION_DEG:", info["max_rotation_deg"])

assert baseline_pass
assert info["collision_frames"] == 0

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=256,
    n_epochs=5,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.0,
    clip_range=0.2,
    policy_kwargs={
        "net_arch": [64, 64],
    },
    verbose=1,
    seed=3944,
    device="cpu",
)

print("\nPPO_TRAINING_STARTED: True")

model.learn(
    total_timesteps=8192,
    progress_bar=False,
)

model_path = OUT / "B394_4_1_PPO"

model.save(str(model_path))

report = {
    "stage": "B394.4.1",
    "timesteps": 8192,
    "observation_dim": 18,
    "action_dim": 6,
    "baseline_reward_v3": float(baseline_reward),
    "baseline_screen_pass": bool(baseline_pass),
    "model_path": str(model_path) + ".zip",
    "ppo_training_completed": True,
    "ppo_improvement_verified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result_path = OUT / "B394_4_1_RESULTS.json"

result_path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("B394.4.1 FINAL SUMMARY")
print("=" * 70)

print("TRAINING_TIMESTEPS:", 8192)
print("BASELINE_SCREEN_PASS:", baseline_pass)
print("MODEL_SAVED:", str(model_path) + ".zip")
print("PPO_TRAINING_COMPLETED: True")
print("PPO_IMPROVEMENT_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result_path)
print("B394.4.1 COMPLETE")

env.close()
