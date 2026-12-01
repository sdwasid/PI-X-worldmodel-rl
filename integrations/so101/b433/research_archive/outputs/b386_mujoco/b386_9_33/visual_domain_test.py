import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for name in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(name), name

ROOT = Path.cwd()

OUT = ROOT / "outputs/b386_mujoco/b386_9_33"

sys.path.insert(
    0, str(ROOT / "outputs/b386_mujoco")
)
sys.path.insert(
    0, str(ROOT / "src")
)

import b386_reward_env

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

assert SCENE.is_file()

b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

REAL_DIR = ROOT / "outputs/b386_mujoco/b386_9_21"

REAL_IMAGES = {
    "front": REAL_DIR / "real_episode27_front.png",
    "wrist": REAL_DIR / "real_episode27_wrist.png",
}

for path in REAL_IMAGES.values():
    assert path.is_file(), f"REAL_IMAGE_MISSING:{path}"

table = pq.read_table(
    DATA,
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

idx = np.flatnonzero(episodes == 27)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

first = int(idx[0])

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

def read_rgb(path):
    image = np.asarray(
        Image.open(path).convert("RGB"),
        dtype=np.uint8,
    )

    assert image.shape == (480, 640, 3)

    return image


real = {
    name: read_rgb(path)
    for name, path in REAL_IMAGES.items()
}

env = None

results = {}

print("========== B386.9.33 VISUAL DOMAIN TEST ==========")

try:

    np.random.seed(42)
    torch.manual_seed(42)

    env = B386ACTPPOEnv(max_steps=1)

    env.reset(seed=42)

    m = env.model
    d = env.data

    # Align with Episode 27 initial state.
    q = np.zeros(6, dtype=np.float64)

    q[:5] = np.deg2rad(state[:5])

    gripper_aid = env.actuator_ids[5]

    lo, hi = m.actuator_ctrlrange[gripper_aid]

    q[5] = (
        lo
        + np.clip(state[5], 0, 100)
        / 100.0 * (hi - lo)
    )

    d.qpos[env.joint_qpos] = q
    d.qvel[:] = 0
    d.qacc_warmstart[:] = 0

    mujoco.mj_forward(m, d)

    sim_raw = env._raw_observation()

    keys = (
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
        "gripper.pos",
    )

    actual_state = np.asarray(
        [sim_raw[k] for k in keys],
        dtype=float,
    )

    assert np.allclose(
        actual_state,
        state,
        atol=0.01,
    ), "INITIAL_STATE_MISMATCH"

    sim = {
        "front": np.asarray(
            sim_raw["front"], dtype=np.uint8
        ).copy(),

        "wrist": np.asarray(
            sim_raw["wrist"], dtype=np.uint8
        ).copy(),
    }

    for name in ("front", "wrist"):

        diff = (
            real[name].astype(np.float32)
            - sim[name].astype(np.float32)
        )

        mae = float(np.mean(np.abs(diff)))

        print(
            "IMAGE_DOMAIN:",
            name,
            "PIXEL_MAE_0_TO_255:",
            round(mae, 3),
        )

    combinations = {
        "A_REAL_REAL": (
            real["front"], real["wrist"]
        ),

        "B_SIM_SIM": (
            sim["front"], sim["wrist"]
        ),

        "C_REAL_FRONT_SIM_WRIST": (
            real["front"], sim["wrist"]
        ),

        "D_SIM_FRONT_REAL_WRIST": (
            sim["front"], real["wrist"]
        ),
    }

    print("\nDEMO_INITIAL_STATE:",
          np.round(state, 3).tolist())

    print("DEMO_FIRST_ACTION:",
          np.round(demo_action, 3).tolist())

    print("\n===== FOUR CONTROLLED PREDICTIONS =====")

    for label, (front, wrist) in combinations.items():

        raw = dict(sim_raw)

        raw["front"] = front.copy()
        raw["wrist"] = wrist.copy()

        # Important: reset action queue for each case.
        env.act_policy.reset()

        with torch.inference_mode():
            action = np.asarray(
                env._act_action(raw),
                dtype=float,
            )

        assert action.shape == (6,)
        assert np.isfinite(action).all()

        error = np.abs(action - demo_action)

        results[label] = {
            "action": action.tolist(),
            "abs_error": error.tolist(),
            "first5_mae": float(error[:5].mean()),
            "gripper_error": float(error[5]),
        }

        print("\nGROUP:", label)

        print(
            "ACT_ACTION:",
            np.round(action, 3).tolist(),
        )

        print(
            "ABS_ERROR:",
            np.round(error, 3).tolist(),
        )

        print(
            "FIRST5_MAE:",
            round(float(error[:5].mean()), 4),
        )

        print(
            "GRIPPER_ERROR:",
            round(float(error[5]), 4),
        )

    print("\n===== COMPARISON =====")

    for label, item in results.items():

        print(
            label,
            "FIRST5_MAE:",
            round(item["first5_mae"], 4),
            "GRIPPER_ERROR:",
            round(item["gripper_error"], 4),
        )

    a = np.asarray(
        results["A_REAL_REAL"]["action"]
    )

    b = np.asarray(
        results["B_SIM_SIM"]["action"]
    )

    print(
        "REAL_VS_SIM_ACTION_L2:",
        round(float(np.linalg.norm(a-b)), 4),
    )

    report = {
        "stage": "B386.9.33",
        "episode": 27,
        "initial_state": state.tolist(),
        "demo_first_action": demo_action.tolist(),
        "results": results,
        "real_sim_action_l2": float(
            np.linalg.norm(a-b)
        ),
        "act_actions_executed": 0,
        "ppo_training": False,
        "active_scale": 0.0,
    }

    path = OUT / "visual_domain_report.json"

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== SAFETY =====")
    print("ACT_INFERENCE: FOUR_FORWARD_CALLS")
    print("ACT_ACTION_EXECUTED: NO")
    print("FULL_ROLLOUT: NO")
    print("SCENE_XML_MODIFIED: NO")
    print("PPO_TRAINING: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")

    print("REPORT_SAVED:", path)
    print("B386_9_33_COMPLETE")

finally:

    if env is not None:
        env.close()
