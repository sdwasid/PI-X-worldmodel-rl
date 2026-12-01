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
    assert not os.environ.get(key), f"UNSAFE:{key}"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco/b386_9_36"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "outputs/b386_mujoco"))

from lerobot.datasets.lerobot_dataset import LeRobotDataset

import b386_reward_env

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

DATA_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

PARQUET = DATA_ROOT / "data/chunk-000/file-000.parquet"

assert SCENE.is_file()
assert PARQUET.is_file()

b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

STEPS = [90, 95, 100, 103]

KEYS = [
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
    root=DATA_ROOT,
)

def to_rgb(value):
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

torch.manual_seed(42)
np.random.seed(42)

env = None
records = []

print("========== B386.9.36 CAMERA ABLATION ==========")
print("EPISODE: 27")
print("STEPS:", STEPS)
print("SCENE: V9")
print("STATE_SOURCE: REAL_DEMONSTRATION")
print("ACT_ACTION_EXECUTED: NO")

try:
    env = B386ACTPPOEnv(max_steps=1)
    env.reset(seed=42)

    m = env.model
    d = env.data

    aid = env.actuator_ids[5]
    low, high = m.actuator_ctrlrange[aid]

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

        q = np.empty(6, dtype=float)
        q[:5] = np.deg2rad(state[:5])
        q[5] = (
            low + np.clip(state[5], 0, 100)
            / 100.0 * (high - low)
        )

        # No mj_step: only forward kinematics/rendering.
        d.qpos[env.joint_qpos] = q
        d.qvel[:] = 0
        d.qacc_warmstart[:] = 0
        mujoco.mj_forward(m, d)

        sim_raw = env._raw_observation()

        aligned = np.asarray(
            [sim_raw[k] for k in KEYS], dtype=float
        )
        assert np.allclose(aligned, state, atol=0.01)

        real = {
            "front": to_rgb(
                sample["observation.images.front"]
            ),
            "wrist": to_rgb(
                sample["observation.images.wrist"]
            ),
        }

        sim = {
            "front": np.asarray(
                sim_raw["front"], dtype=np.uint8
            ).copy(),
            "wrist": np.asarray(
                sim_raw["wrist"], dtype=np.uint8
            ).copy(),
        }

        combinations = {
            "A_REAL_REAL": (
                real["front"], real["wrist"]
            ),
            "B_SIM_SIM": (
                sim["front"], sim["wrist"]
            ),
            "C_REAL_FRONT": (
                real["front"], sim["wrist"]
            ),
            "D_REAL_WRIST": (
                sim["front"], real["wrist"]
            ),
        }

        predictions = {}
        errors = {}

        for label, (front, wrist) in combinations.items():

            raw = {
                k: float(v)
                for k, v in zip(KEYS, state)
            }

            raw["front"] = front.copy()
            raw["wrist"] = wrist.copy()

            env.act_policy.reset()

            with torch.inference_mode():
                action = np.asarray(
                    env._act_action(raw),
                    dtype=float,
                )

            assert action.shape == (6,)
            assert np.isfinite(action).all()

            predictions[label] = action
            errors[label] = np.abs(action - target)

        row = {
            "step": step,
            "demo_action": target.tolist(),
            "predictions": {
                k: v.tolist()
                for k, v in predictions.items()
            },
            "errors": {
                k: v.tolist()
                for k, v in errors.items()
            },
        }

        records.append(row)

        print(f"\n===== STEP {step} =====")
        print("DEMO_GRIPPER:", round(float(target[5]), 3))

        for label in combinations:
            print(
                label,
                "GRIPPER:",
                round(float(predictions[label][5]), 3),
                "GRIPPER_ERROR:",
                round(float(errors[label][5]), 3),
                "JOINT_MAE:",
                round(float(errors[label][:5].mean()), 3),
            )

    print("\n========== B386.9.36 FINAL REPORT ==========")

    summary = {}

    for label in (
        "A_REAL_REAL",
        "B_SIM_SIM",
        "C_REAL_FRONT",
        "D_REAL_WRIST",
    ):

        error = np.asarray(
            [r["errors"][label] for r in records],
            dtype=float,
        )

        summary[label] = {
            "joint_mae": float(error[:, :5].mean()),
            "gripper_mae": float(error[:, 5].mean()),
        }

        print(
            label,
            "JOINT_MAE:",
            round(summary[label]["joint_mae"], 4),
            "GRIPPER_MAE:",
            round(summary[label]["gripper_mae"], 4),
        )

    a = summary["A_REAL_REAL"]["gripper_mae"]
    b = summary["B_SIM_SIM"]["gripper_mae"]
    c = summary["C_REAL_FRONT"]["gripper_mae"]
    d = summary["D_REAL_WRIST"]["gripper_mae"]

    print("\n===== CAMERA CONTRIBUTION =====")
    print(
        "REAL_FRONT_ERROR_REDUCTION:",
        round(b - c, 4),
    )
    print(
        "REAL_WRIST_ERROR_REDUCTION:",
        round(b - d, 4),
    )
    print(
        "REAL_BOTH_ERROR_REDUCTION:",
        round(b - a, 4),
    )

    report = {
        "stage": "B386.9.36",
        "episode": 27,
        "steps": STEPS,
        "scene": str(SCENE),
        "records": records,
        "summary": summary,
        "limitations": [
            "Only four selected demonstration frames.",
            "Simulated object pose is not aligned to the real video.",
            "Camera interactions are not necessarily additive.",
            "Real camera extrinsics remain uncalibrated.",
            "No autonomous control actions were executed.",
        ],
        "active_scale": 0.0,
    }

    path = OUT / "camera_ablation_report.json"

    path.write_text(
        json.dumps(
            report,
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
    print("REPORT_SAVED:", path)
    print("B386_9_36_COMPLETE")

finally:
    if env is not None:
        env.close()
