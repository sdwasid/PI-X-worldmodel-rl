"""B386.6.2: ACT-only policy with MuJoCo physical reward.

Simulation only. No robot connection. No PPO training.
"""

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from safetensors.torch import load_file

HOME = Path.home()
PROJECT = HOME / "Projects/SO101-ACT-Residual-PPO"
SOURCE = HOME / "Downloads/lerobot061-src"

sys.path.insert(0, str(SOURCE / "src"))
sys.path.insert(0, str(PROJECT / "outputs/b379_mujoco"))
sys.path.insert(0, str(PROJECT / "outputs/b386_mujoco"))

from lerobot.policies.act.modeling_act import ACTPolicy
from b379_act_sim_adapter import act_to_mujoco
from b386_reward_env import B386RewardEnv


POLICY = (
    SOURCE
    / "outputs/act_so101_left_to_right_70_20k"
    / "checkpoints/020000/pretrained_model"
)


def main():
    assert os.environ.get("ACTIVE_SCALE") == "0.0"

    print("========== B386.6.2 ACT + REWARD SMOKE ==========")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("DEVICE:", device)
    print("POLICY:", POLICY)

    assert POLICY.is_dir(), "ACT_POLICY_NOT_FOUND"

    policy = ACTPolicy.from_pretrained(str(POLICY)).to(device)
    policy.eval()
    policy.reset()

    stats = load_file(
        str(
            POLICY
            / "policy_preprocessor_step_3_"
              "normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    def stat(feature, name):
        suffix = f"{feature}.{name}"

        matches = [
            value
            for key, value in stats.items()
            if key == suffix or key.endswith("." + suffix)
        ]

        if len(matches) != 1:
            raise RuntimeError(f"STAT_NOT_UNIQUE: {suffix}")

        return matches[0].to(
            device=device,
            dtype=torch.float32,
        )

    def normalize(value, feature):
        return (
            value - stat(feature, "mean")
        ) / stat(feature, "std").clamp(min=1e-8)

    env = B386RewardEnv(
        max_steps=5,
        sim_residual_scale=0.015,
    )

    renderer = None

    try:
        obs, info = env.reset(seed=42)

        model = env.model
        data = env.data

        renderer = mujoco.Renderer(
            model,
            height=480,
            width=640,
        )

        gripper_aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )

        g_low, g_high = model.actuator_ctrlrange[
            gripper_aid
        ]


        test_residual = float(
            os.environ.get("B386_TEST_RESIDUAL_J0", "0.0")
        )

        if not np.isfinite(test_residual):
            raise ValueError("NONFINITE_TEST_RESIDUAL")

        if abs(test_residual) > 1.0:
            raise ValueError("TEST_RESIDUAL_OUT_OF_RANGE")

        print("TEST_RESIDUAL_J0:", test_residual)

        total_reward = 0.0


        print("SCENE:", env.model.names is not None)
        print("OBSERVATION_SHAPE:", obs.shape)

        for iteration in range(5):
            state = np.zeros(6, dtype=np.float32)

            state[:5] = np.rad2deg(
                data.qpos[env.joint_qpos[:5]]
            )

            state[5] = np.clip(
                (
                    data.qpos[env.joint_qpos[5]]
                    - g_low
                )
                / (g_high - g_low)
                * 100.0,
                0.0,
                100.0,
            )

            act_obs = {
                "observation.state": normalize(
                    torch.from_numpy(state).to(device),
                    "observation.state",
                ).unsqueeze(0)
            }

            for name in ("front", "wrist"):
                renderer.update_scene(
                    data,
                    camera=f"{name}_cam",
                )

                rgb = renderer.render().copy()

                image = (
                    torch.from_numpy(rgb)
                    .permute(2, 0, 1)
                    .float()
                    .to(device)
                    / 255.0
                )

                key = f"observation.images.{name}"

                act_obs[key] = normalize(
                    image,
                    key,
                ).unsqueeze(0)

            with torch.inference_mode():
                action = policy.select_action(act_obs)

                action = (
                    action * stat("action", "std")
                    + stat("action", "mean")
                )

            action = (
                action.detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )

            if (
                action.shape != (6,)
                or not np.isfinite(action).all()
            ):
                raise RuntimeError("INVALID_ACT_ACTION")

            # 复用 B379 已存在的动作映射。
            base_ctrl = act_to_mujoco(
                action,
                model,
            )

            # 设置 ACT 基础位置控制目标。
            data.ctrl[:] = base_ctrl

            # 本轮保持 PPO 残差为零。
            # B386 env.step() 对 ACT ctrl 施加零增量，
            # 然后执行 20 个 MuJoCo 物理步进并计算奖励。
            residual = np.zeros(
                6,
                dtype=np.float32,
            )
            residual[0] = test_residual

            # 仅在 MuJoCo 仿真中添加残差。
            # 不修改 ACT 模型或真实机器人安全参数。

            obs, reward, terminated, truncated, info = (
                env.step(residual)
            )

            total_reward += reward

            print(
                f"STEP={iteration + 1}",
                f"reward={reward:.6f}",
                f"distance={info['gripper_distance']:.5f}",
                f"height={info['object_height']:.5f}",
                f"contact={info['dual_contact']}",
                f"success={info['success']}",
            )

            if terminated or truncated:
                break

        print("\n===== FINAL RESULT =====")
        print("TOTAL_REWARD:", total_reward)
        print("FINAL_SUCCESS:", info["success"])
        print("EVER_LIFTED:", info["ever_lifted"])
        print("FINAL_OBJECT_HEIGHT:", info["object_height"])
        print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

        assert np.isfinite(total_reward)
        assert obs.shape == (22,)
        assert np.isfinite(obs).all()

        print("B386_6_2_ACT_REWARD_SMOKE_PASS")

    finally:
        if renderer is not None:
            renderer.close()
        env.close()


if __name__ == "__main__":
    main()
