import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), f"UNSAFE_ENV:{key}"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco/b386_9_34"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "outputs/b386_mujoco"))

from lerobot.datasets.lerobot_dataset import LeRobotDataset

import b386_reward_env

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

DATASET_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

PARQUET = (
    DATASET_ROOT / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file()
assert PARQUET.is_file()

b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

# 只选择关键阶段，避免重复执行完整仿真。
STEPS = [
    1, 10, 20, 40, 60, 80, 90,
    95, 100, 103, 110, 130, 150,
    170, 184, 190, 200, 220, 260, 300,
]

JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

torch.manual_seed(42)
np.random.seed(42)

table = pq.read_table(
    PARQUET,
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

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_ROOT,
)

def image_to_rgb(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    a = np.asarray(value)

    if a.ndim == 3 and a.shape[0] == 3:
        a = np.transpose(a, (1, 2, 0))

    assert a.shape == (480, 640, 3), a.shape

    if np.issubdtype(a.dtype, np.floating):
        if float(a.max()) <= 1.00001:
            a = a * 255.0

    return np.clip(a, 0, 255).astype(np.uint8)

env = None
records = []

print("========== B386.9.34 REAL DEMO INFERENCE ==========")
print("EPISODE: 27")
print("SELECTED_FRAMES:", len(STEPS))
print("IMAGE_SOURCE: REAL_LEROBOT_DATASET")
print("SIM_ACTION_EXECUTION: NO")
print("PPO_TRAINING: NO")

try:
    env = B386ACTPPOEnv(max_steps=1)

    # 只初始化环境，不执行任何 ACT 控制动作。
    env.reset(seed=42)

    for step in STEPS:

        dataset_idx = int(indices[step - 1])
        sample = dataset[dataset_idx]

        sample_episode = int(sample["episode_index"])
        sample_frame = int(sample["frame_index"])

        expected_frame = int(frames[dataset_idx])

        assert sample_episode == 27, (
            "DATASET_INDEX_MISMATCH",
            dataset_idx,
            sample_episode,
        )

        assert sample_frame == expected_frame, (
            "FRAME_INDEX_MISMATCH",
            sample_frame,
            expected_frame,
        )

        state = np.asarray(
            table["observation.state"][dataset_idx].as_py(),
            dtype=float,
        )

        target = np.asarray(
            table["action"][dataset_idx].as_py(),
            dtype=float,
        )

        assert state.shape == (6,)
        assert target.shape == (6,)

        raw = {
            key: float(value)
            for key, value in zip(JOINT_KEYS, state)
        }

        for name in ("front", "wrist"):
            raw[name] = image_to_rgb(
                sample[f"observation.images.{name}"]
            )

        # 当前测试点独立推理，不复用上一测试点的动作队列。
        env.act_policy.reset()

        with torch.inference_mode():
            predicted = np.asarray(
                env._act_action(raw),
                dtype=float,
            )

        assert predicted.shape == (6,)
        assert np.isfinite(predicted).all()

        abs_error = np.abs(predicted - target)

        row = {
            "step": step,
            "frame_index": sample_frame,
            "state": state.tolist(),
            "demo_action": target.tolist(),
            "act_action": predicted.tolist(),
            "abs_error": abs_error.tolist(),
            "joint_mae": float(abs_error[:5].mean()),
            "gripper_error": float(abs_error[5]),
        }

        records.append(row)

        print(
            f"STEP={step:3d}",
            "JOINT_MAE=",
            round(row["joint_mae"], 3),
            "GRIPPER_ERROR=",
            round(row["gripper_error"], 3),
            "DEMO_GRIPPER=",
            round(float(target[5]), 3),
            "ACT_GRIPPER=",
            round(float(predicted[5]), 3),
            flush=True,
        )

    errors = np.asarray(
        [r["abs_error"] for r in records],
        dtype=float,
    )

    print("\n========== B386.9.34 FINAL REPORT ==========")

    print("EVALUATED_FRAMES:", len(records))

    print(
        "FIRST5_JOINT_MAE_DEG:",
        round(float(errors[:, :5].mean()), 4),
    )

    print(
        "GRIPPER_MAE:",
        round(float(errors[:, 5].mean()), 4),
    )

    print("\n===== PER-JOINT MAE =====")

    names = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]

    for i, name in enumerate(names):
        print(
            name,
            "MAE:",
            round(float(errors[:, i].mean()), 4),
        )

    print("\n===== CRITICAL PHASE RESULTS =====")

    for label, start, end in (
        ("APPROACH", 1, 90),
        ("CLOSING", 91, 103),
        ("TRANSPORT", 104, 183),
        ("RELEASE", 184, 220),
        ("RETREAT", 221, 359),
    ):
        selected = [
            r for r in records
            if start <= r["step"] <= end
        ]

        if not selected:
            continue

        print(
            "PHASE:", label,
            "SAMPLES:", len(selected),
            "JOINT_MAE:",
            round(float(np.mean([
                r["joint_mae"] for r in selected
            ])), 3),
            "GRIPPER_MAE:",
            round(float(np.mean([
                r["gripper_error"] for r in selected
            ])), 3),
        )

    print("\n===== GRIPPER CLOSING CHECK =====")

    for row in records:
        if row["step"] in (90, 95, 100, 103, 110, 130, 150):
            print(
                "STEP:", row["step"],
                "DEMO_GRIPPER:",
                round(row["demo_action"][5], 3),
                "ACT_GRIPPER:",
                round(row["act_action"][5], 3),
            )

    report = {
        "stage": "B386.9.34",
        "episode": 27,
        "evaluated_frames": len(records),
        "records": records,
        "joint_mae_deg": float(errors[:, :5].mean()),
        "gripper_mae": float(errors[:, 5].mean()),
        "method": "Teacher-forced real-data single-action inference",
        "limitations": [
            "Only selected frames are evaluated.",
            "Each frame starts with an empty action queue.",
            "This does not measure closed-loop success.",
            "Single-action error is not an entire action-chunk metric.",
        ],
        "active_scale": 0.0,
        "real_robot_connected": False,
    }

    report_path = OUT / "real_demo_inference_report.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== SAFETY =====")
    print("REAL_DATA_INFERENCE: YES")
    print("ACT_ACTION_EXECUTED: NO")
    print("AUTONOMOUS_ROLLOUT: NO")
    print("PPO_TRAINING: NO")
    print("SCENE_XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")

    print("REPORT_SAVED:", report_path)
    print("B386_9_34_COMPLETE")

finally:
    if env is not None:
        env.close()
