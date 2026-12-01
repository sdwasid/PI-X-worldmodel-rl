import os
import sys
import json
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
import torch
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.cwd()

OUT = ROOT / "outputs/b386_mujoco/b386_9_29"
OUT.mkdir(parents=True, exist_ok=True)

SCENE_DIR = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
)

SCENES = {
    "V9": SCENE_DIR / "scene_b386_act70_visual_v9.xml",
    "V11": SCENE_DIR / "scene_b386_act70_visual_v11_optimized.xml",
}

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

for path in SCENES.values():
    assert path.is_file(), path

assert DATASET.is_file()

sys.path.insert(
    0, str(ROOT / "outputs/b386_mujoco")
)
sys.path.insert(
    0, str(ROOT / "src")
)

import b386_reward_env

from b386_act_ppo_joint_env import B386ACTPPOEnv

# 读取 Episode 27 的第一帧。
table = pq.read_table(
    DATASET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(episodes == 27)
indices = indices[np.argsort(frames[indices])]

assert len(indices) == 359

first = int(indices[0])

state = np.asarray(
    table["observation.state"][first].as_py(),
    dtype=float,
)

demo_action = np.asarray(
    table["action"][first].as_py(),
    dtype=float,
)

assert state.shape == (6,)
assert demo_action.shape == (6,)

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

results = {}

print("========== B386.9.29 ACT VISUAL COMPARISON ==========")
print("EPISODE: 27")
print("CONTROL_ACTIONS_EXECUTED: 0")
print("PPO_RESIDUAL: ZERO")
print("ACTIVE_SCALE: 0.0")

print(
    "DEMO_INITIAL_STATE:",
    np.round(state, 3).tolist(),
)

print(
    "DEMO_FIRST_ACTION:",
    np.round(demo_action, 3).tolist(),
)

for version, scene in SCENES.items():

    print(f"\n===== {version} =====", flush=True)

    # 每次只在当前进程内切换场景。
    b386_reward_env.SCENE = scene

    env = None

    try:
        # 固定随机种子，减少额外差异。
        np.random.seed(42)
        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        env = B386ACTPPOEnv(max_steps=1)
        env.reset(seed=42)

        m = env.model
        d = env.data

        q = np.zeros(6, dtype=np.float64)
        q[:5] = np.deg2rad(state[:5])

        aid = env.actuator_ids[5]

        low, high = m.actuator_ctrlrange[aid]

        q[5] = (
            low
            + np.clip(state[5], 0, 100)
            / 100.0
            * (high - low)
        )

        d.qpos[env.joint_qpos] = q
        d.qvel[:] = 0
        d.qacc_warmstart[:] = 0

        for i, actuator_id in enumerate(
            env.actuator_ids
        ):
            lo, hi = m.actuator_ctrlrange[
                actuator_id
            ]

            d.ctrl[actuator_id] = np.clip(
                q[i], lo, hi
            )

        mujoco.mj_forward(m, d)

        raw = env._raw_observation()

        actual_state = np.asarray(
            [raw[key] for key in (
                "shoulder_pan.pos",
                "shoulder_lift.pos",
                "elbow_flex.pos",
                "wrist_flex.pos",
                "wrist_roll.pos",
                "gripper.pos",
            )],
            dtype=float,
        )

        assert np.allclose(
            actual_state, state, atol=0.01
        ), "INITIAL_STATE_MISMATCH"

        image_stats = {}

        for camera in ("front", "wrist"):

            image = np.asarray(raw[camera])

            assert image.shape == (480, 640, 3)

            image_path = (
                OUT / f"{version.lower()}_{camera}.png"
            )

            Image.fromarray(
                image.astype(np.uint8)
            ).save(image_path)

            image_stats[camera] = {
                "mean": float(image.mean()),
                "std": float(image.std()),
                "image": str(image_path),
            }

            print(
                "CAMERA:", camera,
                "MEAN:",
                round(image_stats[camera]["mean"], 3),
                "STD:",
                round(image_stats[camera]["std"], 3),
            )

        env.act_policy.reset()

        # 只推理，不发送控制动作。
        with torch.inference_mode():
            predicted = env._act_action(raw)

        assert predicted.shape == (6,)
        assert np.isfinite(predicted).all()

        error = np.abs(predicted - demo_action)

        results[version] = {
            "scene": str(scene),
            "prediction": predicted.tolist(),
            "absolute_error": error.tolist(),
            "joint_mae_deg": float(
                np.mean(error[:5])
            ),
            "gripper_absolute_error": float(
                error[5]
            ),
            "images": image_stats,
        }

        print(
            "ACT_FIRST_ACTION:",
            np.round(predicted, 3).tolist(),
        )

        print(
            "ABS_ERROR:",
            np.round(error, 3).tolist(),
        )

        print(
            "JOINT_MAE_DEG:",
            round(float(np.mean(error[:5])), 4),
        )

        print(
            "GRIPPER_ABS_ERROR:",
            round(float(error[5]), 4),
        )

    finally:
        if env is not None:
            env.close()

print("\n===== COMPARISON =====")

v9_error = np.asarray(
    results["V9"]["absolute_error"]
)

v11_error = np.asarray(
    results["V11"]["absolute_error"]
)

print(
    "V9_JOINT_MAE_DEG:",
    round(results["V9"]["joint_mae_deg"], 4),
)

print(
    "V11_JOINT_MAE_DEG:",
    round(results["V11"]["joint_mae_deg"], 4),
)

print(
    "JOINT_MAE_CHANGE_DEG:",
    round(
        results["V11"]["joint_mae_deg"]
        - results["V9"]["joint_mae_deg"],
        4,
    ),
)

print(
    "V9_GRIPPER_ERROR:",
    round(float(v9_error[5]), 4),
)

print(
    "V11_GRIPPER_ERROR:",
    round(float(v11_error[5]), 4),
)

print(
    "V9_V11_ACTION_L2_DIFFERENCE:",
    round(
        float(np.linalg.norm(
            np.asarray(results["V11"]["prediction"])
            - np.asarray(results["V9"]["prediction"])
        )),
        4,
    ),
)

report = {
    "stage": "B386.9.29",
    "episode": 27,
    "demo_first_action": demo_action.tolist(),
    "initial_state": state.tolist(),
    "results": results,
    "interpretation_limit": (
        "A single first-action comparison cannot "
        "establish autonomous task success."
    ),
    "act_actions_executed": 0,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

report_path = OUT / "act_v9_v11_comparison.json"

report_path.write_text(
    json.dumps(
        report, ensure_ascii=False, indent=2
    ),
    encoding="utf-8",
)

print("\n===== SAFETY =====")
print("ACT_INFERENCE: YES")
print("ACT_ACTION_EXECUTED: NO")
print("FULL_ROLLOUT: NO")
print("PPO_TRAINING: NO")
print("SCENE_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT_SAVED:", report_path)
print("B386_9_29_COMPLETE")
