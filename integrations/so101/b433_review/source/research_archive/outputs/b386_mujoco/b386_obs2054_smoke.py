"""B386.6.4.1: MuJoCo dual-camera 2054D observation smoke test.

Pure simulation. No ACT/PPO training or real robot access.
"""

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

PROJECT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
SYS_SRC = PROJECT / "src"
ENV_SRC = PROJECT / "outputs/b386_mujoco"

sys.path.insert(0, str(SYS_SRC))
sys.path.insert(0, str(ENV_SRC))

from so101_residual.residual_observation import (
    JOINT_KEYS,
    build_residual_observation,
)
from b386_reward_env import B386RewardEnv


def build_sim_observation(env, renderer):
    model = env.model
    data = env.data

    raw = {}

    # 与 B379 ACT 输入保持一致：
    # 前五维角度，夹爪映射到 0~100。
    state = np.zeros(6, dtype=np.float32)

    qpos = data.qpos[env.joint_qpos]
    state[:5] = np.rad2deg(qpos[:5])

    gripper_aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper",
    )

    if gripper_aid < 0:
        raise RuntimeError("GRIPPER_ACTUATOR_MISSING")

    low, high = model.actuator_ctrlrange[gripper_aid]

    if high <= low:
        raise RuntimeError("INVALID_GRIPPER_RANGE")

    state[5] = np.clip(
        (qpos[5] - low) / (high - low) * 100.0,
        0.0,
        100.0,
    )

    for key, value in zip(JOINT_KEYS, state):
        raw[key] = float(value)

    for camera in ("front", "wrist"):
        camera_name = camera + "_cam"

        renderer.update_scene(
            data,
            camera=camera_name,
        )

        rgb = renderer.render().copy()

        if rgb.shape != (480, 640, 3):
            raise RuntimeError(
                f"INVALID_{camera.upper()}_IMAGE: {rgb.shape}"
            )

        raw[camera] = rgb

    obs = build_residual_observation(raw)

    if obs.shape != (2054,):
        raise RuntimeError(
            f"INVALID_OBSERVATION_SHAPE: {obs.shape}"
        )

    if obs.dtype != np.float32:
        raise RuntimeError("INVALID_OBSERVATION_DTYPE")

    if not np.isfinite(obs).all():
        raise RuntimeError("NONFINITE_OBSERVATION")

    if not (
        np.all((obs[6:] >= 0.0) & (obs[6:] <= 1.0))
    ):
        raise RuntimeError("IMAGE_VALUES_OUT_OF_RANGE")

    return obs


def main():
    print("========== B386.6.4.1 OBS2054 SMOKE ==========")

    env = B386RewardEnv(max_steps=20)
    renderer = None

    try:
        env.reset(seed=42)

        renderer = mujoco.Renderer(
            env.model,
            height=480,
            width=640,
        )

        before = build_sim_observation(env, renderer)

        print("\n===== INITIAL OBSERVATION =====")
        print("OBS_SHAPE:", before.shape)
        print("OBS_DTYPE:", before.dtype)
        print("JOINT_STATE:", before[:6].tolist())
        print("FRONT_RANGE:", (
            float(before[6:1030].min()),
            float(before[6:1030].max()),
        ))
        print("WRIST_RANGE:", (
            float(before[1030:].min()),
            float(before[1030:].max()),
        ))

        # 用仿真专用残差驱动第一个关节。
        action = np.zeros(6, dtype=np.float32)
        action[0] = 0.2

        reward_sum = 0.0

        for _ in range(10):
            _, reward, terminated, truncated, _ = (
                env.step(action)
            )

            reward_sum += reward

            if terminated or truncated:
                break

        after = build_sim_observation(env, renderer)

        print("\n===== AFTER SIMULATION =====")
        print("OBS_SHAPE:", after.shape)
        print("JOINT_STATE:", after[:6].tolist())

        joint_delta = float(
            np.linalg.norm(after[:6] - before[:6])
        )
        front_delta = float(
            np.mean(np.abs(
                after[6:1030] - before[6:1030]
            ))
        )
        wrist_delta = float(
            np.mean(np.abs(
                after[1030:] - before[1030:]
            ))
        )

        print("JOINT_OBS_DELTA:", joint_delta)
        print("FRONT_MEAN_DELTA:", front_delta)
        print("WRIST_MEAN_DELTA:", wrist_delta)
        print("TOTAL_REWARD:", float(reward_sum))

        assert joint_delta > 1e-6, (
            "JOINT_OBSERVATION_NOT_CHANGING"
        )

        # 图像变化应如实记录。
        # 不人为要求两路摄像头变化量必须超过某个阈值。

        print("\n===== SAFETY =====")
        print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
        print("SIMULATION_ONLY: YES")
        print("REAL_ROBOT_CONNECTION: NOT_REQUESTED")
        print("PPO_TRAINING: NOT_STARTED")

        print(
            "\nB386_6_4_1_OBS2054_SMOKE_PASS"
        )

    finally:
        if renderer is not None:
            renderer.close()
        env.close()


if __name__ == "__main__":
    main()
