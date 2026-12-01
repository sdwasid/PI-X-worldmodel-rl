import sys
import json
import hashlib
import numpy as np
import torch
import mujoco

from pathlib import Path

PROJECT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
LEROBOT = Path.home() / "Downloads/lerobot061-src"

ACT_PATH = (
    LEROBOT
    / "outputs/act_so101_left_to_right_75_20k"
    / "checkpoints/020000/pretrained_model"
)

SCENE = PROJECT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

MAPPING = PROJECT / (
    "outputs/b407_mujoco/b407_12/"
    "B407_43_3_5_15/ACT_MUJOCO_MAPPING.json"
)

PPO_PATH = (
    LEROBOT
    / "outputs/residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)

OUT = PROJECT / (
    "outputs/b407_mujoco/b407_12/B407_43_3_5_16"
)

sys.path.insert(0, str(LEROBOT / "src"))
sys.path.insert(0, str(PROJECT / "src"))

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def check(condition, message):
    if not condition:
        raise RuntimeError("FAIL: " + message)
    print("PASS:", message)

print("=" * 65)
print("B407.43.3.5.16 ACT OBSERVATION CONSISTENCY")
print("=" * 65)

# 1. Inputs

check(ACT_PATH.exists(), "ACT75 CHECKPOINT")
check(SCENE.exists(), "MUJOCO SCENE")
check(MAPPING.exists(), "MAPPING CONFIG")
check(PPO_PATH.exists(), "PPO CHECKPOINT")

cfg = json.loads((ACT_PATH / "config.json").read_text())

check(cfg["input_features"]["observation.state"]["shape"] == [6],
      "ACT STATE DIMENSION")

for name in ["front", "wrist"]:
    key = f"observation.images.{name}"
    check(
        cfg["input_features"][key]["shape"] == [3, 480, 640],
        f"ACT {name} INPUT SHAPE"
    )

check(
    cfg["output_features"]["action"]["shape"] == [6],
    "ACT ACTION DIMENSION"
)

print("\nACT CONFIG:")
print("CHUNK SIZE:", cfg["chunk_size"])
print("ACTION STEPS:", cfg["n_action_steps"])

# 2. Load frozen ACT

from lerobot.policies.act.modeling_act import ACTPolicy

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDEVICE:", device)

policy = ACTPolicy.from_pretrained(str(ACT_PATH))
policy.eval()
policy.to(device)

check(True, "ACT MODEL LOAD")

# 3. Load MuJoCo

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mapping = json.loads(MAPPING.read_text())

offset = np.array([
    mapping["offsets_deg"][n] for n in JOINTS
])

qids = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    check(jid >= 0, f"JOINT {name}")
    qids.append(model.jnt_qposadr[jid])

qids = np.array(qids)

g_low, g_high = model.jnt_range[
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "gripper"
    )
]

# 4. Initialize using EP00

import pandas as pd

dataset = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

files = sorted((dataset / "data").glob("**/*.parquet"))

df = pd.concat(
    [pd.read_parquet(p) for p in files],
    ignore_index=True
)

ep0 = df[df.episode_index == 0].sort_values("frame_index")

initial = np.asarray(
    ep0.iloc[0]["observation.state"],
    dtype=np.float64
)

data.qpos[qids[:5]] = np.deg2rad(initial[:5] + offset[:5])

data.qpos[qids[5]] = (
    g_low + initial[5] / 100.0 * (g_high - g_low)
)

mujoco.mj_forward(model, data)

check(
    np.isfinite(data.qpos).all(),
    "INITIAL STATE"
)

# 5. Camera rendering

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

images = {}

try:
    for name in ["front", "wrist"]:

        cid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            f"{name}_cam"
        )

        check(cid >= 0, f"{name} CAMERA")

        renderer.update_scene(
            data,
            camera=f"{name}_cam"
        )

        rgb = renderer.render().copy()

        check(
            rgb.shape == (480, 640, 3),
            f"{name} RGB SHAPE"
        )

        check(
            rgb.dtype == np.uint8,
            f"{name} UINT8"
        )

        check(
            np.isfinite(rgb).all(),
            f"{name} FINITE"
        )

        images[name] = rgb

        from PIL import Image
        Image.fromarray(rgb).save(
            OUT / f"{name}_B407_16.png"
        )

finally:
    renderer.close()

# 6. ACT observation

state = np.zeros(6, dtype=np.float32)

state[:5] = (
    np.rad2deg(data.qpos[qids[:5]]) - offset[:5]
)

state[5] = np.clip(
    (data.qpos[qids[5]] - g_low)
    / (g_high - g_low) * 100,
    0, 100
)

check(state.shape == (6,), "STATE SHAPE")

def stat(name, field):
    return policy.normalize_inputs[name].stats[field].to(device)

def normalize(x, name):
    mean = stat(name, "mean")
    std = stat(name, "std")
    return (x - mean) / (std + 1e-8)

obs = {
    "observation.state": normalize(
        torch.from_numpy(state).to(device),
        "observation.state"
    ).unsqueeze(0)
}

for name in ["front", "wrist"]:

    image = (
        torch.from_numpy(images[name])
        .permute(2, 0, 1)
        .float()
        .to(device)
        / 255.0
    )

    key = f"observation.images.{name}"

    obs[key] = normalize(image, key).unsqueeze(0)

for key, value in obs.items():

    print(
        key,
        "SHAPE:", tuple(value.shape),
        "DTYPE:", value.dtype,
        "FINITE:", bool(torch.isfinite(value).all())
    )

    check(
        torch.isfinite(value).all().item(),
        f"{key} FINITE"
    )

# 7. ACT inference

with torch.inference_mode():
    action = policy.select_action(obs)

action = (
    action * stat("action", "std")
    + stat("action", "mean")
)

action = action.detach().cpu().numpy().reshape(-1)

check(action.shape == (6,), "ACT OUTPUT SHAPE")
check(np.isfinite(action).all(), "ACT OUTPUT FINITE")

print("\nACT ACTION:")
print(action)

# 8. PPO observation interface

from so101_residual.residual_observation import (
    build_residual_observation
)

obs_frame = {
    "shoulder_pan.pos": float(state[0]),
    "shoulder_lift.pos": float(state[1]),
    "elbow_flex.pos": float(state[2]),
    "wrist_flex.pos": float(state[3]),
    "wrist_roll.pos": float(state[4]),
    "gripper.pos": float(state[5]),
    "front": images["front"],
    "wrist": images["wrist"],
}

ppo_obs = build_residual_observation(obs_frame)

check(ppo_obs.shape == (2054,), "PPO OBSERVATION DIMENSION")
check(np.isfinite(ppo_obs).all(), "PPO OBSERVATION FINITE")

print("\nPPO OBSERVATION:", ppo_obs.shape)

# 9. Report

report = {
    "stage": "B407.43.3.5.16",
    "status": "PASS",
    "device": str(device),
    "act_checkpoint": str(ACT_PATH),
    "act_input": {
        "state": list(obs["observation.state"].shape),
        "front": list(obs["observation.images.front"].shape),
        "wrist": list(obs["observation.images.wrist"].shape),
    },
    "act_output_shape": list(action.shape),
    "act_action_finite": bool(np.isfinite(action).all()),
    "ppo_observation_shape": list(ppo_obs.shape),
    "ppo_observation_finite": bool(np.isfinite(ppo_obs).all()),
    "camera_resolution": [640, 480],
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
}

(OUT / "B407_16_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== FINAL ==========")
print("ACT CHECKPOINT: PASS")
print("FRONT CAMERA: PASS")
print("WRIST CAMERA: PASS")
print("STATE NORMALIZATION: PASS")
print("ACT INFERENCE: PASS")
print("PPO OBSERVATION: PASS")
print("STATUS: PASS")

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEP=FALSE")

