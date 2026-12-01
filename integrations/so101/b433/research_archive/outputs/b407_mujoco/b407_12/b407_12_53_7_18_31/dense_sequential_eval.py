import os, sys, json
from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq

HOME = Path.home()
PROJECT = HOME / "Projects/SO101-ACT-Residual-PPO"
SOURCE = HOME / "Downloads/lerobot061-src"

sys.path.insert(0, str(SOURCE / "src"))
sys.path.insert(0, str(PROJECT / "src"))

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from safetensors.torch import load_file
from stable_baselines3 import PPO

from so101_residual.residual_observation import (
    JOINT_KEYS, build_residual_observation
)
from so101_residual.residual_control import (
    ACTIVE_SCALE, RESIDUAL_LIMITS, apply_residual
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert ACTIVE_SCALE == 0.0

ACT_PATH = SOURCE / (
    "outputs/act_so101_left_to_right_75_20k/"
    "checkpoints/020000/pretrained_model"
)

PPO_PATH = SOURCE / (
    "outputs/residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)

ROOT = HOME / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

OUT = PROJECT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_28"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

stats = load_file(
    str(ACT_PATH /
        "policy_preprocessor_step_3_normalizer_processor.safetensors"),
    device="cpu"
)

def stat(feature, name):
    key = f"{feature}.{name}"
    matches = [v for k, v in stats.items()
               if k == key or k.endswith("." + key)]
    assert len(matches) == 1, key
    return matches[0].to(DEVICE).float()

def norm(x, feature):
    return (x - stat(feature, "mean")) / stat(
        feature, "std"
    ).clamp(min=1e-8)

def rgb(x):
    if isinstance(x, torch.Tensor):
        x = x.cpu().numpy()
    x = np.asarray(x)
    if x.ndim == 3 and x.shape[0] == 3:
        x = x.transpose(1, 2, 0)
    assert x.shape == (480, 640, 3), x.shape
    if np.issubdtype(x.dtype, np.floating) and x.max() <= 1.00001:
        x = x * 255
    return np.clip(x, 0, 255).astype(np.uint8)

act = ACTPolicy.from_pretrained(str(ACT_PATH)).to(DEVICE)
act.eval()

ppo = PPO.load(str(PPO_PATH), device="cpu")

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=ROOT
)

table = pq.read_table(
    ROOT / "data/chunk-000/file-000.parquet",
    columns=["episode_index", "frame_index",
             "observation.state", "action"]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

all_results = []

for ep in [0, 18, 37, 56, 74]:

    indices = np.flatnonzero(eps == ep)
    indices = indices[np.argsort(frames[indices])]

    print(f"\n========== EPISODE {ep} ==========")

    # 只在每集开始时重置 ACT
    act.reset()

    errors = []
    joint_errors = []
    residual_norms = []
    predicted_actions = []
    demonstrated_actions = []

    for idx in indices:

        sample = dataset[int(idx)]

        state = np.asarray(
            table["observation.state"][int(idx)].as_py(),
            dtype=np.float32
        )

        raw = {
            k: float(v)
            for k, v in zip(JOINT_KEYS, state)
        }

        raw["front"] = rgb(
            sample["observation.images.front"]
        )
        raw["wrist"] = rgb(
            sample["observation.images.wrist"]
        )

        obs = {
            "observation.state": norm(
                torch.tensor(state, device=DEVICE),
                "observation.state"
            ).unsqueeze(0)
        }

        for camera in ["front", "wrist"]:
            key = f"observation.images.{camera}"
            image = torch.tensor(
                raw[camera], device=DEVICE
            ).permute(2, 0, 1).float() / 255.0

            obs[key] = norm(image, key).unsqueeze(0)

        with torch.inference_mode():
            prediction = act.select_action(obs)
            prediction = (
                prediction * stat("action", "std")
                + stat("action", "mean")
            )

        act_action = prediction.cpu().numpy().reshape(6)

        ppo_obs = build_residual_observation(raw)

        assert ppo_obs.shape == (2054,)
        assert np.isfinite(ppo_obs).all()

        candidate, _ = ppo.predict(
            ppo_obs, deterministic=True
        )

        candidate = np.asarray(
            candidate, dtype=np.float32
        ).reshape(6)

        candidate = np.clip(
            candidate, -1, 1
        ) * RESIDUAL_LIMITS

        final_action, active = apply_residual(
            act_action, candidate
        )

        assert np.all(active == 0)
        assert np.array_equal(final_action, act_action)

        demo = np.asarray(
            table["action"][int(idx)].as_py(),
            dtype=np.float32
        )

        error = np.abs(act_action - demo)

        predicted_actions.append(act_action.copy())
        demonstrated_actions.append(demo.copy())
        errors.append(float(error.mean()))
        joint_errors.append(error.tolist())
        residual_norms.append(float(np.linalg.norm(candidate)))

        if int(frames[idx]) % 50 == 0:
            print(
                f"FRAME={frames[idx]:03d}",
                f"MAE={error.mean():.4f}",
                f"PPO={residual_norms[-1]:.6f}",
                flush=True
            )

    joint_errors = np.asarray(joint_errors)
    np.savez_compressed(
        OUT / f'EP{ep:02d}_ACTIONS.npz',
        predicted=np.asarray(predicted_actions),
        demonstrated=np.asarray(demonstrated_actions),
        frames=frames[indices]
    )

    result = {
        "episode": ep,
        "frames": len(indices),
        "mae_mean": float(np.mean(errors)),
        "mae_median": float(np.median(errors)),
        "mae_p95": float(np.percentile(errors, 95)),
        "joint_mae": joint_errors.mean(axis=0).tolist(),
        "ppo_residual_norm_mean": float(np.mean(residual_norms)),
        "zero_active": True
    }

    all_results.append(result)

    print("EPISODE RESULT:", json.dumps(result))

report = {
    "stage": "B407.12.53.7.18.28",
    "episodes": all_results,
    "total_frames": sum(x["frames"] for x in all_results),
    "overall_mae": float(np.mean([
        x["mae_mean"] for x in all_results
    ])),
    "zero_active": True,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False
}

path = OUT / "DENSE_SEQUENTIAL_REPORT.json"
path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print(json.dumps(report, indent=2))
print("REPORT:", path)
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("SIMULATION_STEPPED=FALSE")
