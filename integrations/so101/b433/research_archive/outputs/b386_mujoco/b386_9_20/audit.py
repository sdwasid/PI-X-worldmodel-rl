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
OUT = ROOT / "outputs/b386_mujoco/b386_9_20"

sys.path.insert(0, str(ROOT / "outputs/b386_mujoco"))
sys.path.insert(0, str(ROOT / "src"))

import b386_reward_env

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

idx = np.flatnonzero(eps == 27)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

state = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float,
)

demo_action = np.asarray(
    table["action"][int(idx[0])].as_py(),
    dtype=float,
)

env = None

try:
    env = B386ACTPPOEnv(max_steps=1)
    env.reset(seed=42)

    m = env.model
    d = env.data

    # 对齐 Episode 27 的初始关节姿态。
    q = np.zeros(6)
    q[:5] = np.deg2rad(state[:5])

    gripper_aid = env.actuator_ids[5]
    lo, hi = m.actuator_ctrlrange[gripper_aid]

    q[5] = (
        lo + np.clip(state[5], 0, 100)
        / 100 * (hi - lo)
    )

    d.qpos[env.joint_qpos] = q
    d.qvel[:] = 0
    d.qacc_warmstart[:] = 0

    for i, aid in enumerate(env.actuator_ids):
        low, high = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(q[i], low, high)

    mujoco.mj_forward(m, d)

    raw = env._raw_observation()

    print("========== B386.9.20 VISUAL AUDIT ==========")

    print(
        "DEMO_INITIAL_STATE:",
        np.round(state, 3).tolist(),
    )

    print(
        "DEMO_FIRST_ACTION:",
        np.round(demo_action, 3).tolist(),
    )

    print("\n===== CAMERA IMAGE STATISTICS =====")

    report = {
        "scene": "V9",
        "episode": 27,
        "initial_state": state.tolist(),
        "demo_first_action": demo_action.tolist(),
        "images": {},
    }

    for name in ("front", "wrist"):
        rgb = np.asarray(raw[name])

        assert rgb.shape == (480, 640, 3)
        assert np.isfinite(rgb).all()

        path = OUT / f"{name}_episode27_initial.png"

        Image.fromarray(
            rgb.astype(np.uint8)
        ).save(path)

        stats = {
            "mean": float(rgb.mean()),
            "std": float(rgb.std()),
            "min": int(rgb.min()),
            "max": int(rgb.max()),
            "near_black_fraction": float(
                np.mean(rgb < 5)
            ),
            "near_white_fraction": float(
                np.mean(rgb > 250)
            ),
        }

        report["images"][name] = stats

        print(
            "CAMERA:", name,
            "MEAN:", round(stats["mean"], 3),
            "STD:", round(stats["std"], 3),
            "MIN:", stats["min"],
            "MAX:", stats["max"],
            "NEAR_BLACK:", round(
                stats["near_black_fraction"], 4
            ),
            "NEAR_WHITE:", round(
                stats["near_white_fraction"], 4
            ),
        )

        print("IMAGE_SAVED:", path)

    print("\n===== NORMALIZATION STATISTICS =====")

    features = [
        "observation.state",
        "observation.images.front",
        "observation.images.wrist",
        "action",
    ]

    for feature in features:
        mean = env._stat(feature, "mean").detach().cpu().numpy()
        std = env._stat(feature, "std").detach().cpu().numpy()

        print(
            "FEATURE:", feature,
            "MEAN_SHAPE:", mean.shape,
            "STD_SHAPE:", std.shape,
            "STD_MIN:", round(float(std.min()), 7),
            "STD_MAX:", round(float(std.max()), 7),
            "FINITE:", bool(
                np.isfinite(mean).all()
                and np.isfinite(std).all()
            ),
        )

    print("\n===== INITIAL ACT PREDICTION =====")

    # 仅推理，不发送控制动作，也不执行物理步进。
    with torch.inference_mode():
        predicted = env._act_action(raw)

    print(
        "ACT_FIRST_ACTION:",
        np.round(predicted, 3).tolist(),
    )

    print(
        "FIRST_ACTION_ABS_DIFFERENCE:",
        np.round(
            np.abs(predicted - demo_action), 3
        ).tolist(),
    )

    report["act_first_action"] = predicted.tolist()
    report["first_action_abs_difference"] = (
        np.abs(predicted - demo_action).tolist()
    )

    path = OUT / "visual_audit_report.json"

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== SAFETY =====")
    print("ACT_INFERENCE: ONE_STEP_ONLY")
    print("ACT_ACTION_EXECUTED: NO")
    print("PPO_TRAINING: NO")
    print("SCENE_XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B386_9_20_COMPLETE")

finally:
    if env is not None:
        env.close()
