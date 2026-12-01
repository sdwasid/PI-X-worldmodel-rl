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
    assert not os.environ.get(key), key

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
    JOINT_KEYS,
    build_residual_observation,
)

from so101_residual.residual_control import (
    ACTIVE_SCALE,
    RESIDUAL_LIMITS,
    apply_residual,
)

assert ACTIVE_SCALE == 0.0

# ==================================================
# PATHS
# ==================================================

ACT_PATH = (
    SOURCE
    / "outputs/act_so101_left_to_right_75_20k"
    / "checkpoints/020000/pretrained_model"
)

PPO_PATH = (
    SOURCE
    / "outputs/residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)

DATASET_ROOT = (
    HOME
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

PARQUET = DATASET_ROOT / "data/chunk-000/file-000.parquet"

OUT = PROJECT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_27"
)

EPISODES = [0, 18, 37, 56, 74]

# 每集抽取5个时间位置
OFFSETS = [0, 59, 119, 199, 299]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)

# ==================================================
# MODEL LOADING
# ==================================================

print("========== MODEL LOADING ==========")
print("DEVICE:", DEVICE)

assert ACT_PATH.is_dir()
assert PPO_PATH.is_file()
assert PARQUET.is_file()

act = ACTPolicy.from_pretrained(str(ACT_PATH))
act = act.to(DEVICE)
act.eval()

stats = load_file(
    str(
        ACT_PATH
        / "policy_preprocessor_step_3_normalizer_processor.safetensors"
    ),
    device="cpu",
)

ppo = PPO.load(str(PPO_PATH), device="cpu")

assert ppo.observation_space.shape == (2054,)
assert ppo.action_space.shape == (6,)

print("ACT75: PASS")
print("PPO8E: PASS")
print("PPO_OBSERVATION:", ppo.observation_space.shape)
print("PPO_ACTION:", ppo.action_space.shape)

# ==================================================
# NORMALIZATION
# ==================================================

def get_stat(feature, name):
    suffix = f"{feature}.{name}"

    matches = [
        value
        for key, value in stats.items()
        if key == suffix or key.endswith("." + suffix)
    ]

    if len(matches) != 1:
        raise RuntimeError(f"STAT_NOT_UNIQUE: {suffix}")

    return matches[0].to(
        device=DEVICE,
        dtype=torch.float32,
    )


def normalize(value, feature):
    return (
        value - get_stat(feature, "mean")
    ) / get_stat(feature, "std").clamp(min=1e-8)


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


def act_inference(raw):
    state = np.array(
        [raw[key] for key in JOINT_KEYS],
        dtype=np.float32,
    )

    obs = {
        "observation.state": normalize(
            torch.from_numpy(state).to(DEVICE),
            "observation.state",
        ).unsqueeze(0)
    }

    for camera in ("front", "wrist"):
        image = (
            torch.from_numpy(raw[camera])
            .permute(2, 0, 1)
            .float()
            .to(DEVICE)
            / 255.0
        )

        key = f"observation.images.{camera}"

        obs[key] = normalize(
            image,
            key,
        ).unsqueeze(0)

    act.reset()

    with torch.inference_mode():
        prediction = act.select_action(obs)

        prediction = (
            prediction * get_stat("action", "std")
            + get_stat("action", "mean")
        )

    result = prediction.detach().cpu().numpy().reshape(-1)

    assert result.shape == (6,)
    assert np.isfinite(result).all()

    return result


# ==================================================
# DATASET
# ==================================================

print("\n========== DATASET LOADING ==========")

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

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_ROOT,
)

# ==================================================
# JOINT INFERENCE
# ==================================================

records = []

print("\n========== FIVE EPISODE INFERENCE ==========")

for ep in EPISODES:

    indices = np.flatnonzero(episodes == ep)
    indices = indices[np.argsort(frames[indices])]

    assert len(indices) > max(OFFSETS), (
        ep,
        len(indices),
    )

    print(f"\n----- EPISODE {ep:02d} -----")

    for offset in OFFSETS:

        idx = int(indices[offset])

        sample = dataset[idx]

        assert int(sample["episode_index"]) == ep

        state = np.asarray(
            table["observation.state"][idx].as_py(),
            dtype=np.float32,
        )

        assert state.shape == (6,)

        raw = {
            key: float(value)
            for key, value in zip(JOINT_KEYS, state)
        }

        for camera in ("front", "wrist"):
            raw[camera] = image_to_rgb(
                sample[f"observation.images.{camera}"]
            )

        # ACT inference
        act_action = act_inference(raw)

        # PPO 2054D observation
        ppo_obs = build_residual_observation(raw)

        assert ppo_obs.shape == (2054,)
        assert ppo_obs.dtype == np.float32
        assert np.isfinite(ppo_obs).all()

        # PPO candidate residual
        candidate, _ = ppo.predict(
            ppo_obs,
            deterministic=True,
        )

        candidate = np.asarray(
            candidate,
            dtype=np.float32,
        ).reshape(-1)

        assert candidate.shape == (6,)
        assert np.isfinite(candidate).all()

        candidate = np.clip(
            candidate,
            -1.0,
            1.0,
        ) * RESIDUAL_LIMITS

        # Zero-active fusion
        final_action, active_residual = apply_residual(
            act_action,
            candidate,
        )

        assert np.all(active_residual == 0.0)
        assert np.allclose(final_action, act_action, atol=0.0)

        demo_action = np.asarray(
            table["action"][idx].as_py(),
            dtype=np.float32,
        )

        record = {
            "episode": ep,
            "frame_index": int(frames[idx]),
            "act_action": act_action.tolist(),
            "ppo_candidate_residual": candidate.tolist(),
            "active_residual": active_residual.tolist(),
            "final_action": final_action.tolist(),
            "demo_action": demo_action.tolist(),
            "act_demo_mae": float(
                np.mean(np.abs(act_action - demo_action))
            ),
            "ppo_candidate_norm": float(
                np.linalg.norm(candidate)
            ),
            "zero_active_verified": bool(
                np.array_equal(final_action, act_action)
                and np.all(active_residual == 0.0)
            ),
        }

        records.append(record)

        print(
            f"EP={ep:02d}",
            f"FRAME={frames[idx]:03d}",
            f"ACT_MAE={record['act_demo_mae']:.4f}",
            f"PPO_NORM={record['ppo_candidate_norm']:.5f}",
            "ZERO_ACTIVE=PASS",
            flush=True,
        )

# ==================================================
# FINAL REPORT
# ==================================================

assert len(records) == 25

assert all(
    r["zero_active_verified"]
    for r in records
)

report = {
    "stage": "B407.12.53.7.18.27",
    "act_model": str(ACT_PATH),
    "ppo_model": str(PPO_PATH),
    "dataset": str(DATASET_ROOT),
    "episodes": EPISODES,
    "samples_per_episode": len(OFFSETS),
    "total_samples": len(records),
    "act_demo_mae_mean": float(
        np.mean([r["act_demo_mae"] for r in records])
    ),
    "ppo_candidate_norm_mean": float(
        np.mean([r["ppo_candidate_norm"] for r in records])
    ),
    "zero_active_pass": True,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
    "ppo_training": False,
    "records": records,
    "status": "PASS",
}

path = OUT / "JOINT_INFERENCE_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL ==========")
print("TOTAL_SAMPLES:", len(records))
print("ACT_DEMO_MAE:", report["act_demo_mae_mean"])
print("PPO_CANDIDATE_NORM:", report["ppo_candidate_norm_mean"])
print("ZERO_ACTIVE: PASS")
print("REPORT:", path)
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEPPED=FALSE")
