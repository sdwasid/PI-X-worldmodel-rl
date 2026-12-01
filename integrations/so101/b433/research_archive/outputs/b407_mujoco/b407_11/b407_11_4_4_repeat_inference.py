import json
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_11"
OUT.mkdir(parents=True, exist_ok=True)

CKPT = ROOT / (
    "outputs/b398_vla/b398_3_finetune/"
    "B398_3_6_SMOLVLA_1000/checkpoints/"
    "001000/pretrained_model"
)

FRONT = OUT / "B407_11_4_front_reference.png"
WRIST = OUT / "B407_11_4_wrist_reference.png"

REPORT = OUT / "B407_11_4_4_REPORT.json"
NPZ = OUT / "B407_11_4_4_ACTIONS.npz"

STATE = np.array([
    -18.198000000000004,
    -89.582,
    34.769,
    97.538,
    13.626,
    51.491,
], dtype=np.float32)

TASK = "Pick up the object and place it on the right."

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load_image(path):
    require(path.is_file(), f"IMAGE_MISSING:{path}")

    rgb = np.array(
        Image.open(path).convert("RGB"),
        dtype=np.uint8,
    )

    require(rgb.shape == (480, 640, 3), "INVALID_IMAGE")

    x = torch.from_numpy(
        np.ascontiguousarray(rgb.transpose(2, 0, 1))
    ).float() / 255.0

    x = F.interpolate(
        x.unsqueeze(0),
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    ).contiguous()

    return x

def make_observation(front, wrist):
    return {
        "observation.state": torch.tensor(
            STATE, dtype=torch.float32
        ).reshape(1, 6).clone(),

        "observation.images.camera1": front.clone(),
        "observation.images.camera2": wrist.clone(),

        "task": TASK,
    }

def action_to_numpy(action):
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()

    return np.asarray(action, dtype=np.float32)

print("========== B407.11.4.4 START ==========")
print("DEVICE:", DEVICE)

require(
    torch.cuda.is_available(),
    "CUDA_NOT_AVAILABLE",
)

require(
    float(__import__("os").environ.get("ACTIVE_SCALE", "-1")) == 0.0,
    "ACTIVE_SCALE_NOT_ZERO",
)

front = load_image(FRONT)
wrist = load_image(WRIST)

print("FRONT_SHA256:", sha256(FRONT))
print("WRIST_SHA256:", sha256(WRIST))

config = json.loads(
    (CKPT / "config.json").read_text()
)

chunk = int(config["chunk_size"])
max_dim = int(config["max_action_dim"])

require(chunk == 50, "UNEXPECTED_CHUNK_SIZE")
require(max_dim == 32, "UNEXPECTED_ACTION_DIM")

print("CHUNK_SIZE:", chunk)
print("MAX_ACTION_DIM:", max_dim)

print("\n========== LOAD MODEL ONCE ==========")

policy = SmolVLAPolicy.from_pretrained(
    str(CKPT),
    local_files_only=True,
).to(DEVICE)

policy.eval()

preprocess, postprocess = load_pretrained_policy_processors(
    str(CKPT),
    preprocessor_overrides={
        "device_processor": {"device": DEVICE}
    },
)

print("MODEL_LOADED: PASS")

# 固定噪声：使用独立CPU随机数生成器。
generator = torch.Generator(device="cpu")
generator.manual_seed(407114)

fixed_noise = torch.randn(
    (1, chunk, max_dim),
    generator=generator,
    dtype=torch.float32,
).to(DEVICE)

print("FIXED_NOISE_SHAPE:", tuple(fixed_noise.shape))

results = {}

def infer(group, noise_mode, reset_each_time):
    outputs = []
    durations = []

    print(f"\n========== GROUP {group} ==========")

    for i in range(5):

        if reset_each_time:
            policy.reset()

        observation = make_observation(front, wrist)
        batch = preprocess(observation)

        noise = None if noise_mode == "random" else fixed_noise.clone()

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            raw = policy.predict_action_chunk(
                batch,
                noise=noise,
            )

            action = postprocess(raw)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        action = action_to_numpy(action)

        require(
            action.shape == (1, 50, 6),
            f"INVALID_OUTPUT_SHAPE:{action.shape}",
        )

        require(
            np.isfinite(action).all(),
            "NONFINITE_ACTION",
        )

        outputs.append(action[0].copy())
        durations.append(elapsed)

        print(
            f"{group} RUN={i+1}/5 "
            f"TIME={elapsed:.4f}s "
            f"FIRST_ACTION={np.round(action[0,0],3).tolist()}",
            flush=True,
        )

    outputs = np.stack(outputs)

    differences = outputs - outputs[0]

    metrics = {
        "noise_mode": noise_mode,
        "reset_each_time": reset_each_time,
        "max_difference": float(np.max(np.abs(differences))),
        "mean_difference": float(np.mean(np.abs(differences))),
        "mean_inference_seconds": float(np.mean(durations)),
        "all_finite": bool(np.isfinite(outputs).all()),
    }

    results[group] = outputs

    print("GROUP_METRICS:", json.dumps(metrics))

    return metrics

try:
    metrics = {}

    metrics["A"] = infer(
        "A",
        noise_mode="random",
        reset_each_time=False,
    )

    metrics["B"] = infer(
        "B",
        noise_mode="fixed",
        reset_each_time=False,
    )

    metrics["C"] = infer(
        "C",
        noise_mode="fixed",
        reset_each_time=True,
    )

    report = {
        "stage": "B407.11.4.4",
        "device": DEVICE,
        "model": str(CKPT),
        "state": STATE.tolist(),
        "front_sha256": sha256(FRONT),
        "wrist_sha256": sha256(WRIST),
        "chunk_size": chunk,
        "max_action_dim": max_dim,
        "fixed_noise_seed": 407114,
        "fixed_noise_shape": list(fixed_noise.shape),
        "inference_count": 15,
        "metrics": metrics,
        "simulation_stepped": False,
        "action_executed": False,
        "active_scale": 0.0,
        "hardware_deployment_allowed": False,
        "status": "COMPLETED",
    }

    np.savez_compressed(
        NPZ,
        group_A=results["A"],
        group_B=results["B"],
        group_C=results["C"],
        fixed_noise=fixed_noise.cpu().numpy(),
        state=STATE,
    )

    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== B407.11.4.4 FINAL ==========")

    for group in ["A", "B", "C"]:
        m = metrics[group]
        print(
            f"GROUP_{group}_MAX_DIFF:",
            round(m["max_difference"], 8),
        )
        print(
            f"GROUP_{group}_MEAN_DIFF:",
            round(m["mean_difference"], 8),
        )

    print("SIMULATION_STEPPED: False")
    print("ACTION_EXECUTED: False")
    print("ACTIVE_SCALE: 0.0")
    print("HARDWARE_DEPLOYMENT_ALLOWED: False")
    print("REPORT:", REPORT)
    print("ACTIONS:", NPZ)

except Exception as exc:
    print("B407.11.4.4 ERROR:", repr(exc))
    raise

finally:
    del policy
    torch.cuda.empty_cache()
