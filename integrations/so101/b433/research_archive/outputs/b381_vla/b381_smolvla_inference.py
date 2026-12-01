import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors

MODEL = "lerobot/smolvla_base"

OUT = (
    Path.home()
    / "Projects/SO101-ACT-Residual-PPO"
    / "outputs/b381_vla"
)

OUT.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "CUDA_NOT_AVAILABLE"

device = torch.device("cuda")

print("========== B381.7.2 LOAD MODEL ==========")

policy = SmolVLAPolicy.from_pretrained(
    MODEL,
    local_files_only=True,
)

policy = policy.to(device)
policy.eval()

preprocess, postprocess = load_pretrained_policy_processors(
    MODEL,
    preprocessor_overrides={
        "device_processor": {"device": "cuda"}
    },
)

print("MODEL_LOAD_PASS")
print("PROCESSOR_LOAD_PASS")

print("\n========== PREPARE INPUT ==========")

# 合成测试图像：仅用于验证模型推理接口。
front = torch.zeros(
    (1, 3, 256, 256),
    dtype=torch.float32,
)

wrist = torch.zeros(
    (1, 3, 256, 256),
    dtype=torch.float32,
)

state = torch.zeros(
    (1, 6),
    dtype=torch.float32,
)

task = "Pick up the object and place it on the right."

observation = {
    "observation.state": state,
    "observation.images.camera1": front,
    "observation.images.camera2": wrist,
    "task": task,
}

print("TASK:", task)
print("STATE_SHAPE:", tuple(state.shape))
print("FRONT_SHAPE:", tuple(front.shape))
print("WRIST_SHAPE:", tuple(wrist.shape))

print("\n========== PREPROCESS ==========")

batch = preprocess(observation)

print("PREPROCESS_PASS")

for key, value in batch.items():
    if isinstance(value, torch.Tensor):
        print(
            key,
            tuple(value.shape),
            value.dtype,
            value.device,
        )

print("\n========== REAL VLA INFERENCE ==========")

start = time.perf_counter()

with torch.inference_mode():
    actions = policy.predict_action_chunk(batch)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("INFERENCE_PASS")

if not isinstance(actions, torch.Tensor):
    raise RuntimeError("ACTION_NOT_TENSOR")

print("ACTION_SHAPE:", tuple(actions.shape))

assert actions.ndim == 3, "ACTION_RANK_INVALID"
assert actions.shape[0] == 1, "BATCH_DIM_INVALID"
assert actions.shape[-1] == 6, "ACTION_DIM_INVALID"
assert torch.isfinite(actions).all(), "ACTION_NONFINITE"

print("\n========== POSTPROCESS ==========")

actions_cpu = postprocess(actions)

if isinstance(actions_cpu, torch.Tensor):
    result = actions_cpu.detach().cpu().numpy()
else:
    result = np.asarray(actions_cpu)

assert np.isfinite(result).all()

np.save(
    OUT / "b381_smolvla_actions.npy",
    result,
)

report = {
    "stage": "B381.7.2",
    "model": MODEL,
    "device": "cuda",
    "task": task,
    "image_source": "synthetic",
    "robot_state_source": "synthetic",
    "action_shape": list(result.shape),
    "inference_seconds": round(elapsed, 4),
    "action_mean_abs": float(np.mean(np.abs(result))),
    "action_max_abs": float(np.max(np.abs(result))),
    "hardware_execution": False,
    "active_scale": 0.0,
    "status": "PASS",
}

(OUT / "b381_smolvla_inference_report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2)
)

print("\n========== RESULT ==========")

print("ACTION_SHAPE:", result.shape)
print("FIRST_ACTION:", result.reshape(-1, 6)[0].tolist())
print("INFERENCE_SECONDS:", round(elapsed, 4))
print("GPU_ALLOCATED_GB:", round(
    torch.cuda.memory_allocated() / 1024**3, 3
))

print("ACTIONS_SAVED:", OUT / "b381_smolvla_actions.npy")
print("REPORT_SAVED:", OUT / "b381_smolvla_inference_report.json")

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_EXECUTION=FALSE")
print("B381_7_2_SMOLVLA_INFERENCE_PASS")
