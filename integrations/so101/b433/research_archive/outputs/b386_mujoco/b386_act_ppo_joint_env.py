
"""B386: ACT + Residual PPO + MuJoCo joint environment.

Simulation only.
ACTIVE_SCALE must remain 0.0.
PPO residuals affect only the MuJoCo controller.
"""

import os
import sys
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

import gymnasium as gym
import mujoco
import numpy as np
import torch

from gymnasium import spaces
from safetensors.torch import load_file
from stable_baselines3 import PPO

HOME = Path.home()
PROJECT = HOME / "Projects/SO101-ACT-Residual-PPO"
SOURCE = HOME / "Downloads/lerobot061-src"

sys.path.insert(0, str(SOURCE / "src"))
sys.path.insert(0, str(PROJECT / "outputs/b379_mujoco"))
sys.path.insert(0, str(PROJECT / "outputs/b386_mujoco"))
sys.path.insert(0, str(PROJECT / "src"))

from lerobot.policies.act.modeling_act import ACTPolicy
from so101_residual.residual_observation import (
    JOINT_KEYS,
    build_residual_observation,
)
from b379_act_sim_adapter import act_to_mujoco
from b386_reward_env import B386RewardEnv


POLICY_PATH = (
    SOURCE
    / "outputs/act_so101_left_to_right_70_20k"
    / "checkpoints/020000/pretrained_model"
)

PPO_DIR = SOURCE / "outputs"

CHECKPOINTS = {
    "SAFE_INIT": (
        PPO_DIR
        / "residual_ppo_obs2054_safe_init_20261009.zip"
    ),
    "PAIR_UPDATE_8E": (
        PPO_DIR
        / "residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
    ),
}


class B386ACTPPOEnv(B386RewardEnv):

    def __init__(self, max_steps=10):
        super().__init__(
            max_steps=max_steps,
            sim_residual_scale=0.015,
        )

        self.observation_space = spaces.Box(
            low=-1_000_000.0,
            high=1_000_000.0,
            shape=(2054,),
            dtype=np.float32,
        )

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.act_policy = ACTPolicy.from_pretrained(
            str(POLICY_PATH)
        ).to(self.device)

        self.act_policy.eval()

        self.stats = load_file(
            str(
                POLICY_PATH
                / "policy_preprocessor_step_3_"
                  "normalizer_processor.safetensors"
            ),
            device="cpu",
        )

        self.renderer = mujoco.Renderer(
            self.model,
            height=480,
            width=640,
        )

        self.last_act_action = None
        self.last_base_ctrl = None

    def _stat(self, feature, name):
        suffix = f"{feature}.{name}"

        matches = [
            value
            for key, value in self.stats.items()
            if key == suffix or key.endswith("." + suffix)
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"STAT_NOT_UNIQUE: {suffix}"
            )

        return matches[0].to(
            device=self.device,
            dtype=torch.float32,
        )

    def _normalize(self, value, feature):
        return (
            value - self._stat(feature, "mean")
        ) / self._stat(feature, "std").clamp(min=1e-8)

    def _raw_observation(self):
        state = np.zeros(6, dtype=np.float32)

        qpos = self.data.qpos[self.joint_qpos]

        state[:5] = np.rad2deg(qpos[:5])

        gripper_aid = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )

        low, high = self.model.actuator_ctrlrange[
            gripper_aid
        ]

        if high <= low:
            raise RuntimeError("INVALID_GRIPPER_RANGE")

        state[5] = np.clip(
            (qpos[5] - low) / (high - low) * 100.0,
            0.0,
            100.0,
        )

        raw = {
            key: float(value)
            for key, value in zip(JOINT_KEYS, state)
        }

        for name in ("front", "wrist"):
            self.renderer.update_scene(
                self.data,
                camera=f"{name}_cam",
            )

            rgb = self.renderer.render().copy()

            if rgb.shape != (480, 640, 3):
                raise RuntimeError(
                    f"INVALID_{name.upper()}_IMAGE"
                )

            raw[name] = rgb

        return raw

    def _ppo_observation(self, raw):
        obs = build_residual_observation(raw)

        if obs.shape != (2054,):
            raise RuntimeError("INVALID_PPO_OBS_SHAPE")

        if not np.isfinite(obs).all():
            raise RuntimeError("NONFINITE_PPO_OBS")

        return obs

    def _act_action(self, raw):
        state = np.array(
            [raw[key] for key in JOINT_KEYS],
            dtype=np.float32,
        )

        observation = {
            "observation.state": self._normalize(
                torch.from_numpy(state).to(self.device),
                "observation.state",
            ).unsqueeze(0)
        }

        for name in ("front", "wrist"):
            image = (
                torch.from_numpy(raw[name])
                .permute(2, 0, 1)
                .float()
                .to(self.device)
                / 255.0
            )

            key = f"observation.images.{name}"

            observation[key] = self._normalize(
                image,
                key,
            ).unsqueeze(0)

        with torch.inference_mode():
            action = self.act_policy.select_action(
                observation
            )

            action = (
                action * self._stat("action", "std")
                + self._stat("action", "mean")
            )

        result = (
            action.detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        if (
            result.shape != (6,)
            or not np.isfinite(result).all()
        ):
            raise RuntimeError("INVALID_ACT_ACTION")

        return result

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)

        self.act_policy.reset()

        self.last_act_action = None
        self.last_base_ctrl = None

        raw = self._raw_observation()

        return self._ppo_observation(raw), {
            "simulation_only": True,
            "act_enabled": True,
        }

    def step(self, action):
        action = np.asarray(
            action,
            dtype=np.float32,
        )

        if (
            action.shape != (6,)
            or not np.isfinite(action).all()
            or not self.action_space.contains(action)
        ):
            raise ValueError("INVALID_PPO_RESIDUAL")

        raw_before = self._raw_observation()

        act_action = self._act_action(raw_before)

        base_ctrl = act_to_mujoco(
            act_action,
            self.model,
        )

        self.last_act_action = act_action.copy()
        self.last_base_ctrl = base_ctrl.copy()

        # 只作用于 MuJoCo 内存中的位置控制器。
        # ACTIVE_SCALE=0.0 始终不变。
        self.data.ctrl[:] = base_ctrl

        (
            _,
            reward,
            terminated,
            truncated,
            info,
        ) = super().step(action)

        raw_after = self._raw_observation()
        obs = self._ppo_observation(raw_after)

        info["act_action"] = act_action.tolist()
        info["base_ctrl"] = base_ctrl.tolist()
        info["ppo_residual"] = action.tolist()
        info["sim_residual_scale"] = (
            self.sim_residual_scale
        )
        info["act_enabled"] = True

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def close(self):
        if getattr(self, "renderer", None) is not None:
            self.renderer.close()
            self.renderer = None

        super().close()


def main():
    print("========== B386.6.6 JOINT ENV TEST ==========")

    env = B386ACTPPOEnv(max_steps=3)

    try:
        print("DEVICE:", env.device)
        print("OBS_SPACE:", env.observation_space.shape)
        print("ACTION_SPACE:", env.action_space.shape)

        for name, path in CHECKPOINTS.items():
            print("\n===== PPO:", name, "=====")

            assert path.is_file(), (
                f"CHECKPOINT_NOT_FOUND: {path}"
            )

            ppo = PPO.load(
                str(path),
                device="cpu",
            )

            assert ppo.observation_space.shape == (2054,)
            assert ppo.action_space.shape == (6,)

            obs, _ = env.reset(seed=42)

            total_reward = 0.0

            for step in range(3):
                residual, _ = ppo.predict(
                    obs,
                    deterministic=True,
                )

                (
                    obs,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(residual)

                total_reward += reward

                print(
                    f"STEP={step + 1}",
                    f"reward={reward:.6f}",
                    f"distance={info['gripper_distance']:.6f}",
                    f"height={info['object_height']:.6f}",
                    f"residual_max={np.max(np.abs(residual)):.8f}",
                    f"success={info['success']}",
                )

                assert obs.shape == (2054,)
                assert np.isfinite(obs).all()
                assert np.isfinite(reward)

                if terminated or truncated:
                    break

            print("TOTAL_REWARD:", total_reward)
            print("FINAL_SUCCESS:", info["success"])
            print("EVER_LIFTED:", info["ever_lifted"])

        print("\n===== SAFETY =====")
        print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
        print("REAL_ROBOT_CONNECTION: NOT_REQUESTED")
        print("SERIAL_CONNECTION: NOT_REQUESTED")
        print("TORQUE_ENABLE: NOT_REQUESTED")
        print("PPO_TRAINING: NOT_STARTED")

        print("\nB386_6_6_JOINT_ENV_PASS")

    finally:
        env.close()


if __name__ == "__main__":
    main()
