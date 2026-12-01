
"""B386.6.7: First on-policy PPO training using MuJoCo rewards.

Pure simulation. Existing ACT/PPO checkpoints are never overwritten.
"""

import json
import os
import sys
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

HOME = Path.home()
PROJECT = HOME / "Projects/SO101-ACT-Residual-PPO"
SOURCE = HOME / "Downloads/lerobot061-src"

sys.path.insert(
    0, str(PROJECT / "outputs/b386_mujoco")
)

from b386_act_ppo_joint_env import B386ACTPPOEnv

OUT = PROJECT / "outputs/b386_mujoco"
CHECKPOINT = (
    SOURCE
    / "outputs/residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)

OUTPUT_MODEL = OUT / "b386_ppo_online_smoke.zip"
OUTPUT_METRICS = OUT / "b386_ppo_online_smoke_metrics.json"

N_STEPS = 8
TOTAL_TIMESTEPS = 8


class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []
        self.successes = []
        self.contacts = []
        self.lifted = []

    def _on_step(self):
        rewards = self.locals["rewards"]
        infos = self.locals["infos"]

        for reward, info in zip(rewards, infos):
            reward = float(reward)

            if not np.isfinite(reward):
                raise RuntimeError("NONFINITE_REWARD")

            self.rewards.append(reward)
            self.successes.append(bool(info.get("success", False)))
            self.contacts.append(
                bool(info.get("dual_contact", False))
            )
            self.lifted.append(
                bool(info.get("ever_lifted", False))
            )

        return True


def main():
    print("========== B386.6.7 PPO ONLINE TRAINING ==========")

    assert CHECKPOINT.is_file(), "PPO_CHECKPOINT_NOT_FOUND"

    if OUTPUT_MODEL.exists() or OUTPUT_METRICS.exists():
        raise RuntimeError("OUTPUT_ALREADY_EXISTS")

    torch.manual_seed(42)
    np.random.seed(42)

    env = B386ACTPPOEnv(max_steps=4)

    try:
        print("OBS_SPACE:", env.observation_space.shape)
        print("ACTION_SPACE:", env.action_space.shape)
        print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

        # ACT 固定参数，不参与任何梯度更新。
        env.act_policy.eval()

        for p in env.act_policy.parameters():
            p.requires_grad_(False)

        assert all(
            not p.requires_grad
            for p in env.act_policy.parameters()
        )

        print("ACT_FROZEN: PASS")

        model = PPO.load(
            str(CHECKPOINT),
            env=env,
            device="cpu",
            n_steps=N_STEPS,
            batch_size=8,
            n_epochs=2,
            learning_rate=1e-5,
            verbose=1,
        )

        assert model.observation_space.shape == (2054,)
        assert model.action_space.shape == (6,)

        print("ROLLOUT_STEPS:", model.n_steps)
        print("PPO_EPOCHS:", model.n_epochs)

        # 比较 PPO 更新前后的实际权重。
        before = {
            name: value.detach().cpu().clone()
            for name, value
            in model.policy.state_dict().items()
        }

        callback = RewardCallback()

        print("\n===== START MUJOCO INTERACTION =====")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callback,
            reset_num_timesteps=True,
            progress_bar=False,
        )

        print("\n===== TRAINING METRICS =====")

        max_delta = 0.0
        changed_tensors = 0

        for name, value in model.policy.state_dict().items():
            current = value.detach().cpu()
            previous = before[name]

            if current.is_floating_point():
                delta = float(
                    (current - previous).abs().max()
                )

                if not np.isfinite(delta):
                    raise RuntimeError(
                        f"NONFINITE_WEIGHT_DELTA: {name}"
                    )

                max_delta = max(max_delta, delta)

                if delta > 0:
                    changed_tensors += 1

        rewards = np.asarray(
            callback.rewards,
            dtype=np.float64,
        )

        print("COLLECTED_STEPS:", len(rewards))
        print("TOTAL_REWARD:", float(rewards.sum()))
        print("MEAN_REWARD:", float(rewards.mean()))
        print("MAX_PARAMETER_DELTA:", max_delta)
        print("CHANGED_TENSORS:", changed_tensors)
        print("ANY_CONTACT:", any(callback.contacts))
        print("ANY_LIFT:", any(callback.lifted))
        print("ANY_SUCCESS:", any(callback.successes))

        assert len(rewards) == TOTAL_TIMESTEPS, (
            "ROLLOUT_STEP_COUNT_MISMATCH"
        )

        assert np.isfinite(rewards).all()
        assert max_delta > 0.0, "PPO_PARAMETERS_UNCHANGED"
        assert changed_tensors > 0

        assert all(
            not p.requires_grad
            for p in env.act_policy.parameters()
        )

        print("\nPPO_PARAMETER_UPDATE: PASS")
        print("ACT_REMAINS_FROZEN: PASS")

        report = {
            "stage": "B386.6.7",
            "simulation_only": True,
            "active_scale": 0.0,
            "act_frozen": True,
            "observation_dim": 2054,
            "action_dim": 6,
            "collected_steps": len(rewards),
            "total_reward": float(rewards.sum()),
            "mean_reward": float(rewards.mean()),
            "ppo_max_parameter_delta": max_delta,
            "ppo_changed_tensors": changed_tensors,
            "any_contact": any(callback.contacts),
            "any_lift": any(callback.lifted),
            "any_success": any(callback.successes),
            "task_improvement_verified": False,
        }

        # 只在验证成功后生成独立结果。
        with OUTPUT_METRICS.open(
            "x", encoding="utf-8"
        ) as f:
            json.dump(
                report, f, indent=2, ensure_ascii=False
            )

        model.save(str(OUTPUT_MODEL))

        print("\n===== OUTPUT =====")
        print("MODEL:", OUTPUT_MODEL)
        print("METRICS:", OUTPUT_METRICS)

        print("\n===== SAFETY =====")
        print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
        print("REAL_ROBOT_CONNECTION: NOT_REQUESTED")
        print("SERIAL_CONNECTION: NOT_REQUESTED")
        print("TORQUE_ENABLE: NOT_REQUESTED")

        print("\nB386_6_7_PPO_ONLINE_TRAINING_PASS")

    finally:
        env.close()


if __name__ == "__main__":
    main()
