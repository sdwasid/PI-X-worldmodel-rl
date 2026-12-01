import os
import json
import inspect
from pathlib import Path

import numpy as np
import torch

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HOME = Path.home()

CKPT = HOME / (
    "Downloads/lerobot061-src/outputs/"
    "act_so101_left_to_right_70_20k/"
    "checkpoints/020000/pretrained_model"
)

DATASET_ROOT = Path('/home/pc-workzl/.cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75')

OUT = HOME / (
    "Projects/SO101-ACT-Residual-PPO/"
    "outputs/b386_mujoco/b386_9_104"
)

assert CKPT.is_dir(), CKPT
assert DATASET_ROOT.is_dir(), DATASET_ROOT

print("========== B386.9.104 ==========", flush=True)

print("CUDA_AVAILABLE:", torch.cuda.is_available(), flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("DEVICE:", device, flush=True)

print("\n========== DATASET ==========", flush=True)

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_ROOT,
)

print("DATASET_LENGTH:", len(dataset), flush=True)

sample = dataset[0]

required = (
    "observation.state",
    "observation.images.front",
    "observation.images.wrist",
    "action",
)

for key in required:
    assert key in sample, f"MISSING_KEY: {key}"

    tensor = sample[key]

    assert isinstance(tensor, torch.Tensor)
    assert torch.isfinite(tensor).all()

    print(
        key,
        list(tensor.shape),
        str(tensor.dtype),
        flush=True,
    )

assert tuple(sample["observation.state"].shape) == (6,)
assert tuple(sample["observation.images.front"].shape) == (
    3, 480, 640
)
assert tuple(sample["observation.images.wrist"].shape) == (
    3, 480, 640
)
assert tuple(sample["action"].shape) == (6,)

print("REAL_DUAL_CAMERA_DATA: PASS", flush=True)

print("\n========== ACT MODEL ==========", flush=True)

policy = ACTPolicy.from_pretrained(
    str(CKPT),
    local_files_only=True,
)

policy = policy.to(device)
policy.eval()

if hasattr(policy, "reset"):
    policy.reset()

print("ACT70_MODEL_LOADED: PASS", flush=True)

print("\n========== PRE/POST PROCESSORS ==========", flush=True)

signature = inspect.signature(make_pre_post_processors)

print("FACTORY_SIGNATURE:", signature, flush=True)

kwargs = {
    "policy_cfg": policy.config,
    "pretrained_path": str(CKPT),
}

if "preprocessor_overrides" in signature.parameters:
    kwargs["preprocessor_overrides"] = {
        "device_processor": {"device": device}
    }

preprocessor, postprocessor = make_pre_post_processors(
    **kwargs
)

print("PREPROCESSOR_LOADED: PASS", flush=True)
print("POSTPROCESSOR_LOADED: PASS", flush=True)

batch = {
    key: sample[key].unsqueeze(0)
    for key in (
        "observation.state",
        "observation.images.front",
        "observation.images.wrist",
    )
}

processed = preprocessor(batch)

for key in batch:
    assert key in processed, (
        f"PREPROCESSOR_REMOVED_KEY: {key}"
    )

    tensor = processed[key]

    assert isinstance(tensor, torch.Tensor)
    assert torch.isfinite(tensor).all()

    print(
        "PROCESSED:",
        key,
        list(tensor.shape),
        str(tensor.device),
        flush=True,
    )

print("\n========== REAL INFERENCE ==========", flush=True)

with torch.inference_mode():
    normalized_action = policy.select_action(processed)
    final_action = postprocessor(normalized_action)

if isinstance(final_action, dict):
    final_action = final_action["action"]

assert isinstance(final_action, torch.Tensor)

action = final_action.detach().cpu().numpy()

assert action.shape == (1, 6), action.shape
assert np.isfinite(action).all()

predicted = action[0].astype(float)

reference = (
    sample["action"]
    .detach()
    .cpu()
    .numpy()
    .astype(float)
)

print("ACT_OUTPUT_SHAPE:", list(action.shape), flush=True)

print(
    "PREDICTED_ACTION:",
    np.round(predicted, 5).tolist(),
    flush=True,
)

print(
    "REFERENCE_ACTION:",
    np.round(reference, 5).tolist(),
    flush=True,
)

print(
    "ABSOLUTE_DIFFERENCE:",
    np.round(
        np.abs(predicted - reference), 5
    ).tolist(),
    flush=True,
)

report = {
    "stage": "B386.9.104",
    "checkpoint": str(CKPT),
    "dataset": str(DATASET_ROOT),
    "device": device,
    "real_images_used": True,
    "preprocessor_used": True,
    "postprocessor_used": True,
    "predicted_action": predicted.tolist(),
    "reference_action": reference.tolist(),
    "act_inference_pass": True,
    "mujoco_action_dispatched": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

report_path = OUT / "act70_real_inference_report.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========", flush=True)
print("ACT70_MODEL_LOADED: PASS", flush=True)
print("REAL_DUAL_CAMERA_INPUT: PASS", flush=True)
print("ACT70_REAL_INFERENCE: PASS", flush=True)
print("ACT_OUTPUT_6D_FINITE: PASS", flush=True)
print("MUJOCO_ACTION_DISPATCH: NO", flush=True)
print("PPO_TRAINING: NO", flush=True)
print("REAL_ROBOT_CONNECTION: NO", flush=True)
print("ACTIVE_SCALE: 0.0", flush=True)
print("REPORT:", report_path, flush=True)
print("B386_9_104_COMPLETE", flush=True)
