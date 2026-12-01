import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import mujoco
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco/b386_9_35"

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

PARQUET = DATASET_ROOT / "data/chunk-000/file-000.parquet"

assert SCENE.is_file()
assert PARQUET.is_file()

b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

STEPS = [1, 40, 80, 90, 95, 100, 103]

JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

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
    table["episode_index"].to_numpy(), dtype=int
)
frames = np.asarray(
    table["frame_index"].to_numpy(), dtype=int
)

indices = np.flatnonzero(episodes == 27)
indices = indices[np.argsort(frames[indices])]

assert len(indices) == 359

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_ROOT,
)

def rgb(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    arr = np.asarray(value)

    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))

    assert arr.shape == (480, 640, 3), arr.shape

    if np.issubdtype(arr.dtype, np.floating):
        if arr.max() <= 1.00001:
            arr = arr * 255.0

    return np.clip(arr, 0, 255).astype(np.uint8)

np.random.seed(42)
torch.manual_seed(42)

env = None
records = []

print("========== B386.9.35 FINAL REPORT ==========")
print("EPISODE: 27")
print("SCENE: V9")
print("SELECTED_STEPS:", STEPS)
print("STATE_SOURCE: REAL_DEMONSTRATION")
print("REAL_ROBOT_CONNECTION: NO")
print("ACTIVE_SCALE: 0.0")

try:
    env = B386ACTPPOEnv(max_steps=1)
    env.reset(seed=42)

    model = env.model
    data = env.data

    gripper_aid = env.actuator_ids[5]
    low, high = model.actuator_ctrlrange[gripper_aid]

    for step in STEPS:
        index = int(indices[step - 1])
        sample = dataset[index]

        assert int(sample["episode_index"]) == 27
        assert int(sample["frame_index"]) == int(frames[index])

        state = np.asarray(
            table["observation.state"][index].as_py(),
            dtype=float,
        )
        target = np.asarray(
            table["action"][index].as_py(),
            dtype=float,
        )

        assert state.shape == (6,)
        assert target.shape == (6,)

        q = np.zeros(6, dtype=float)
        q[:5] = np.deg2rad(state[:5])
        q[5] = (
            low
            + np.clip(state[5], 0, 100)
            / 100.0 * (high - low)
        )

        # 将仿真关节状态强制对齐真实示教。
        # 不执行物理积分，不发送控制动作。
        data.qpos[env.joint_qpos] = q
        data.qvel[:] = 0
        data.qacc_warmstart[:] = 0

        mujoco.mj_forward(model, data)

        sim_raw = env._raw_observation()

        actual_state = np.asarray(
            [sim_raw[k] for k in JOINT_KEYS],
            dtype=float,
        )

        assert np.allclose(
            actual_state, state, atol=0.01
        ), "STATE_ALIGNMENT_FAILED"

        real_raw = {
            k: float(v)
            for k, v in zip(JOINT_KEYS, state)
        }

        for camera in ("front", "wrist"):
            real_raw[camera] = rgb(
                sample[f"observation.images.{camera}"]
            )

        # 只改变图像，保持六维状态完全相同。
        predictions = {}

        for label, raw in (
            ("REAL", real_raw),
            ("SIM", sim_raw),
        ):
            env.act_policy.reset()

            with torch.inference_mode():
                action = np.asarray(
                    env._act_action(raw),
                    dtype=float,
                )

            assert action.shape == (6,)
            assert np.isfinite(action).all()

            predictions[label] = action

        real_action = predictions["REAL"]
        sim_action = predictions["SIM"]

        real_error = np.abs(real_action - target)
        sim_error = np.abs(sim_action - target)

        row = {
            "step": step,
            "demo_gripper": float(target[5]),
            "real_gripper": float(real_action[5]),
            "sim_gripper": float(sim_action[5]),
            "real_joint_mae": float(
                real_error[:5].mean()
            ),
            "sim_joint_mae": float(
                sim_error[:5].mean()
            ),
            "real_gripper_error": float(
                real_error[5]
            ),
            "sim_gripper_error": float(
                sim_error[5]
            ),
            "action_l2_difference": float(
                np.linalg.norm(real_action - sim_action)
            ),
        }

        records.append(row)

        print(
            f"STEP={step:3d}",
            f"DEMO_G={target[5]:7.3f}",
            f"REAL_G={real_action[5]:7.3f}",
            f"SIM_G={sim_action[5]:7.3f}",
            f"REAL_JMAE={row['real_joint_mae']:.3f}",
            f"SIM_JMAE={row['sim_joint_mae']:.3f}",
            f"ACTION_L2={row['action_l2_difference']:.3f}",
            flush=True,
        )

    print("\n===== SUMMARY =====")

    for key in (
        "real_joint_mae",
        "sim_joint_mae",
        "real_gripper_error",
        "sim_gripper_error",
        "action_l2_difference",
    ):
        print(
            key.upper(),
            round(float(np.mean(
                [r[key] for r in records]
            )), 4),
        )

    print("\n===== CLOSING STAGE =====")

    for r in records:
        if r["step"] in (90, 95, 100, 103):
            print(
                "STEP:", r["step"],
                "DEMO:", round(r["demo_gripper"], 3),
                "REAL:", round(r["real_gripper"], 3),
                "SIM:", round(r["sim_gripper"], 3),
            )

    report_path = OUT / "visual_input_comparison.json"

    report_path.write_text(
        json.dumps(
            {
                "stage": "B386.9.35",
                "episode": 27,
                "records": records,
                "method": "Teacher-forced state with real versus simulated images",
                "limitations": [
                    "Simulated object pose is not replayed from demonstration.",
                    "Only selected early frames are evaluated.",
                    "No collision or occlusion accuracy is established.",
                    "This is not a closed-loop success measurement.",
                ],
                "active_scale": 0.0,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== SAFETY =====")
    print("ACT_INFERENCE: YES")
    print("ACT_ACTION_EXECUTED: NO")
    print("PHYSICS_STEPS: 0")
    print("PPO_TRAINING: NO")
    print("XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")

    print("REPORT_SAVED:", report_path)
    print("B386_9_35_COMPLETE")

finally:
    if env is not None:
        env.close()
