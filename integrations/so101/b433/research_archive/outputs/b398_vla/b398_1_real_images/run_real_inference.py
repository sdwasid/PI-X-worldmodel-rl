import os
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors

ROOT = Path.cwd()

OUT = ROOT / (
    "outputs/b398_vla/"
    "b398_1_real_images"
)

DATASET_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

MODEL = "/home/pc-workzl/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert DATASET_ROOT.is_dir()
assert torch.cuda.is_available(), "CUDA_NOT_AVAILABLE"

OUT.mkdir(parents=True, exist_ok=True)

print("========== B398.1.4 REAL DATA ==========")

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_ROOT,
)

sample = dataset[0]

print("DATASET_LENGTH:", len(dataset))
print("SAMPLE_KEYS:", list(sample.keys()))

required = [
    "observation.images.front",
    "observation.images.wrist",
    "observation.state",
]

for key in required:
    assert key in sample, f"MISSING_FEATURE: {key}"

front = sample["observation.images.front"]
wrist = sample["observation.images.wrist"]
state = sample["observation.state"]

assert isinstance(front, torch.Tensor)
assert isinstance(wrist, torch.Tensor)

def prepare_image(image, name):

    image = image.detach().cpu().float()

    assert image.ndim == 3, (
        f"{name}_INVALID_IMAGE_RANK"
    )

    if image.shape[0] == 3:
        pass
    elif image.shape[-1] == 3:
        image = image.permute(2, 0, 1)
    else:
        raise RuntimeError(
            f"{name}_INVALID_CHANNELS"
        )

    assert torch.isfinite(image).all()

    if image.max() > 1.0:
        image = image / 255.0

    assert image.min() >= 0.0
    assert image.max() <= 1.0

    image = F.interpolate(
        image.unsqueeze(0),
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    )

    return image.contiguous()

front = prepare_image(front, "FRONT")
wrist = prepare_image(wrist, "WRIST")

state = torch.as_tensor(
    state,
    dtype=torch.float32,
).reshape(1, -1)

assert state.shape == (1, 6)
assert torch.isfinite(state).all()

print("FRONT_SHAPE:", tuple(front.shape))
print("WRIST_SHAPE:", tuple(wrist.shape))
print("STATE_SHAPE:", tuple(state.shape))
print("STATE_VALUES:", state[0].tolist())

assert float(front.std()) > 0.001, (
    "FRONT_IMAGE_NEAR_CONSTANT"
)

assert float(wrist.std()) > 0.001, (
    "WRIST_IMAGE_NEAR_CONSTANT"
)

print("REAL_IMAGE_VALIDATION: PASS")

print()
print("========== LOAD SMOLVLA ==========")

device = torch.device("cuda")

policy = SmolVLAPolicy.from_pretrained(
    MODEL,
    local_files_only=True,
)

policy = policy.to(device)
policy.eval()

preprocess, postprocess = (
    load_pretrained_policy_processors(
        MODEL,
        preprocessor_overrides={
            "device_processor": {
                "device": "cuda"
            }
        },
    )
)

print("MODEL_LOAD_PASS")
print("PROCESSOR_LOAD_PASS")

print()
print("========== PREPARE OBSERVATION ==========")

task = (
    "Pick up the object and place it on the right."
)

observation = {
    "observation.state": state,
    "observation.images.camera1": front,
    "observation.images.camera2": wrist,
    "task": task,
}

print("TASK:", task)

batch = preprocess(observation)

for key, value in batch.items():

    if isinstance(value, torch.Tensor):
        print(
            "INPUT:",
            key,
            tuple(value.shape),
            value.dtype,
        )

print("PREPROCESS_PASS")

print()
print("========== REAL IMAGE INFERENCE ==========")

start = time.perf_counter()

with torch.inference_mode():
    actions = policy.predict_action_chunk(batch)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

assert isinstance(actions, torch.Tensor)
assert actions.ndim == 3
assert actions.shape[0] == 1
assert actions.shape[1] == 50
assert actions.shape[2] == 6
assert torch.isfinite(actions).all()

print("INFERENCE_PASS")
print("RAW_ACTION_SHAPE:", tuple(actions.shape))

result = postprocess(actions)

if isinstance(result, torch.Tensor):
    result = result.detach().cpu().numpy()
else:
    result = np.asarray(result)

assert result.shape == (1, 50, 6)
assert np.isfinite(result).all()

dst = OUT / "B398_1_4_REAL_ACTIONS.npy"

np.save(dst, result)

report = {
    "stage": "B398.1.4",
    "model": MODEL,
    "dataset": str(DATASET_ROOT),
    "sample_index": 0,
    "image_source": "real_recorded_dataset",
    "state_source": "real_recorded_dataset",
    "front_shape": list(front.shape),
    "wrist_shape": list(wrist.shape),
    "state_shape": list(state.shape),
    "action_shape": list(result.shape),
    "task": task,
    "inference_seconds": elapsed,
    "action_mean_abs": float(
        np.mean(np.abs(result))
    ),
    "action_max_abs": float(
        np.max(np.abs(result))
    ),
    "active_scale": 0.0,
    "hardware_execution": False,
    "training_started": False,
    "status": "PASS",
}

report_path = OUT / "B398_1_4_REPORT.json"

report_path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B398.1.4 RESULTS ==========")
print("REAL_FRONT: PASS")
print("REAL_WRIST: PASS")
print("REAL_STATE: PASS")
print("ACTION_SHAPE:", result.shape)
print("FIRST_ACTION:", result[0, 0].tolist())
print("ACTION_MEAN_ABS:", report["action_mean_abs"])
print("ACTION_MAX_ABS:", report["action_max_abs"])
print("INFERENCE_SECONDS:", round(elapsed, 4))
print("ACTIONS_SAVED:", dst)
print("REPORT_SAVED:", report_path)
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_EXECUTION: False")
print("TRAINING_STARTED: False")
print("B398.1.4 PASS")
