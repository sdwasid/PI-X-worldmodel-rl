import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import mujoco
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco/b386_9_37"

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

table = pq.read_table(
    PARQUET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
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
        if float(arr.max()) <= 1.00001:
            arr = arr * 255.0

    return np.clip(arr, 0, 255).astype(np.uint8)

# Each row: real wrist | simulated wrist | absolute pixel difference.
W, H = 480, 360
HEADER = 35

canvas = Image.new(
    "RGB",
    (W * 3, (H + HEADER) * len(STEPS)),
    "white",
)

draw = ImageDraw.Draw(canvas)

records = []
env = None

print("===== B386.9.37 WRIST VISUAL COMPARISON =====")
print("EPISODE: 27")
print("STEPS:", STEPS)
print("SCENE: V9")

try:
    env = B386ACTPPOEnv(max_steps=1)
    env.reset(seed=42)

    model = env.model
    data = env.data

    aid = env.actuator_ids[5]
    low, high = model.actuator_ctrlrange[aid]

    for row, step in enumerate(STEPS):
        index = int(indices[step - 1])
        sample = dataset[index]

        assert int(sample["episode_index"]) == 27
        assert int(sample["frame_index"]) == int(frames[index])

        state = np.asarray(
            table["observation.state"][index].as_py(),
            dtype=float,
        )

        q = np.empty(6, dtype=float)
        q[:5] = np.deg2rad(state[:5])
        q[5] = (
            low
            + np.clip(state[5], 0, 100)
            / 100.0
            * (high - low)
        )

        # Kinematics only: no physical stepping.
        data.qpos[env.joint_qpos] = q
        data.qvel[:] = 0
        data.qacc_warmstart[:] = 0

        mujoco.mj_forward(model, data)

        real = to_rgb(
            sample["observation.images.wrist"]
        )

        sim = np.asarray(
            env._raw_observation()["wrist"],
            dtype=np.uint8,
        ).copy()

        assert sim.shape == real.shape

        diff = np.abs(
            real.astype(np.int16)
            - sim.astype(np.int16)
        ).astype(np.uint8)

        mae = float(diff.mean())

        images = [
            Image.fromarray(real),
            Image.fromarray(sim),
            Image.fromarray(diff),
        ]

        labels = [
            "REAL WRIST",
            "SIM WRIST V9",
            "ABS PIXEL DIFF",
        ]

        y = row * (H + HEADER)

        for col, (image, label) in enumerate(
            zip(images, labels)
        ):
            canvas.paste(
                image.resize((W, H)),
                (col * W, y + HEADER),
            )

            draw.text(
                (col * W + 8, y + 10),
                f"STEP {step} | {label}",
                fill="black",
            )

        records.append({
            "step": step,
            "frame_index": int(frames[index]),
            "state": state.tolist(),
            "pixel_mae": mae,
        })

        print(
            f"STEP={step}",
            f"PIXEL_MAE={mae:.3f}",
            f"REAL_MEAN={real.mean():.3f}",
            f"SIM_MEAN={sim.mean():.3f}",
        )

    image_path = OUT / "wrist_real_vs_sim_4frames.png"
    canvas.save(image_path)

    report_path = OUT / "wrist_visual_report.json"

    report_path.write_text(
        json.dumps(
            {
                "stage": "B386.9.37",
                "episode": 27,
                "scene": str(SCENE),
                "records": records,
                "image": str(image_path),
                "limitations": [
                    "Pixel MAE is not a calibrated camera metric.",
                    "Object pose is not aligned frame by frame.",
                    "No ACT inference or physics steps were executed.",
                ],
                "active_scale": 0.0,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== FINAL REPORT =====")
    print("IMAGE:", image_path)
    print("REPORT:", report_path)
    print("FRAMES:", len(records))
    print("PHYSICS_STEPS: 0")
    print("ACT_INFERENCE: NO")
    print("ACT_ACTION_EXECUTED: NO")
    print("PPO_TRAINING: NO")
    print("XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B386_9_37_COMPLETE")

finally:
    if env is not None:
        env.close()
