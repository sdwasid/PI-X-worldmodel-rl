import os
import json
import gc
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors


assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert torch.cuda.is_available()

ROOT = Path.cwd()

OUT = ROOT / "outputs/b398_vla/b398_4_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

DATA_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
)

BASE_MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--lerobot--smolvla_base"
    / "snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
)

FINE_MODEL = (
    ROOT
    / "outputs/b398_vla/b398_3_finetune"
    / "B398_3_6_SMOLVLA_1000"
    / "checkpoints/001000/pretrained_model"
)

DATASETS = [
    "rollout_so101_dagger_forward2cm_correction10_20261011_20261011_111941",
    "rollout_so101_dagger_forward2cm_correction11_20261011_20261011_112452",
    "rollout_so101_dagger_forward2cm_correction12_20261011_20261011_113334",
    "rollout_so101_dagger_forward2cm_correction13_20261011_20261011_113723",
    "rollout_so101_dagger_forward2cm_correction14_20261011_20261011_114048",
    "rollout_so101_dagger_left2cm_centered_correction17_20261011",
    "rollout_so101_dagger_left2cm_centered_correction18_20261011",
    "rollout_so101_dagger_left2cm_lateral_correction22_20261011",
    "rollout_so101_dagger_left2cm_lateral_correction23_20261011",
    "rollout_so101_dagger_left2cm_lateral_correction24_20261011",
]

TASK = "Move the tissue from the left container to the right container"

DEVICE = "cuda"

assert BASE_MODEL.is_dir()
assert (FINE_MODEL / "model.safetensors").is_file()


def prepare_image(image):
    image = torch.as_tensor(image).detach().cpu().float()

    if image.shape[0] != 3:
        assert image.shape[-1] == 3
        image = image.permute(2, 0, 1)

    assert torch.isfinite(image).all()

    if image.max() > 1.0:
        image = image / 255.0

    assert image.min() >= 0.0
    assert image.max() <= 1.0

    return F.interpolate(
        image.unsqueeze(0),
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    ).contiguous()


def load_samples():
    samples = []

    for name in DATASETS:
        path = DATA_ROOT / name

        ds = LeRobotDataset(
            repo_id=f"local/{name}",
            root=path,
        )

        assert len(ds) >= 50, f"DATASET_TOO_SHORT: {name}"

        # 每组选择两个观测点，确保50步参考动作不越界。
        indices = [
            max(0, len(ds) // 4),
            max(0, len(ds) // 2),
        ]

        for index in indices:
            assert index + 50 <= len(ds), name

            item = ds[index]

            reference = np.stack([
                np.asarray(
                    ds[j]["action"],
                    dtype=np.float32,
                ).reshape(6)
                for j in range(index, index + 50)
            ])

            samples.append({
                "dataset": name,
                "index": index,
                "front": prepare_image(
                    item["observation.images.front"]
                ),
                "wrist": prepare_image(
                    item["observation.images.wrist"]
                ),
                "state": torch.as_tensor(
                    item["observation.state"],
                    dtype=torch.float32,
                ).reshape(1, 6),
                "reference": reference,
            })

    return samples


def evaluate_model(model_path, samples, label):

    print()
    print("========== LOAD", label, "==========", flush=True)

    policy = SmolVLAPolicy.from_pretrained(
        str(model_path),
        local_files_only=True,
    ).to(DEVICE)

    policy.eval()

    preprocess, postprocess = load_pretrained_policy_processors(
        str(model_path),
        preprocessor_overrides={
            "device_processor": {
                "device": DEVICE,
            }
        },
    )

    predictions = []
    records = []

    start = time.perf_counter()

    for i, sample in enumerate(samples):

        observation = {
            "observation.state": sample["state"],
            "observation.images.camera1": sample["front"],
            "observation.images.camera2": sample["wrist"],
            "task": TASK,
        }

        with torch.inference_mode():
            batch = preprocess(observation)
            raw = policy.predict_action_chunk(batch)
            action = postprocess(raw)

        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        else:
            action = np.asarray(action)

        assert action.shape == (1, 50, 6)
        assert np.isfinite(action).all()

        prediction = action[0].astype(np.float32)
        reference = sample["reference"]

        error = prediction - reference

        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error ** 2)))

        predictions.append(prediction)

        records.append({
            "dataset": sample["dataset"],
            "index": sample["index"],
            "mae": mae,
            "rmse": rmse,
            "prediction_first": prediction[0].tolist(),
            "reference_first": reference[0].tolist(),
        })

        print(
            f"{label} {i+1}/{len(samples)} "
            f"MAE={mae:.5f} RMSE={rmse:.5f}",
            flush=True,
        )

    elapsed = time.perf_counter() - start

    predictions = np.stack(predictions)

    del policy, preprocess, postprocess
    gc.collect()
    torch.cuda.empty_cache()

    return predictions, records, elapsed


print("========== B398.3.14 LOAD DATA ==========", flush=True)

samples = load_samples()

assert len(samples) == 20

print("SAMPLES:", len(samples))
print("REFERENCE_ACTIONS:", len(samples) * 50)

reference = np.stack([
    s["reference"] for s in samples
])

base_pred, base_records, base_time = evaluate_model(
    BASE_MODEL,
    samples,
    "BASE",
)

fine_pred, fine_records, fine_time = evaluate_model(
    FINE_MODEL,
    samples,
    "FINETUNED",
)


def metrics(pred):
    error = pred - reference

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "per_joint_mae": (
            np.mean(np.abs(error), axis=(0, 1)).tolist()
        ),
        "prediction_jump_mean": float(
            np.mean(np.abs(np.diff(pred, axis=1)))
        ),
        "reference_jump_mean": float(
            np.mean(np.abs(np.diff(reference, axis=1)))
        ),
    }


base_metrics = metrics(base_pred)
fine_metrics = metrics(fine_pred)

report = {
    "stage": "B398.3.14",
    "samples": len(samples),
    "action_horizon": 50,
    "action_dim": 6,
    "reference_label_type": "unverified_recorded_actions",
    "independence_verified": False,
    "base": base_metrics,
    "finetuned": fine_metrics,
    "base_seconds": base_time,
    "finetuned_seconds": fine_time,
    "per_sample_base": base_records,
    "per_sample_finetuned": fine_records,
    "active_scale": 0.0,
    "hardware_execution": False,
}

report_path = OUT / "B398_3_14_COMPARISON.json"

report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

np.savez_compressed(
    OUT / "B398_3_14_ACTIONS.npz",
    base=base_pred,
    finetuned=fine_pred,
    reference=reference,
)

print()
print("========== B398.3.14 FINAL ==========")
print("SAMPLES:", len(samples))
print("ACTION_HORIZON:", 50)
print("BASE_MAE:", round(base_metrics["mae"], 6))
print("FINETUNED_MAE:", round(fine_metrics["mae"], 6))
print("BASE_RMSE:", round(base_metrics["rmse"], 6))
print("FINETUNED_RMSE:", round(fine_metrics["rmse"], 6))
print("BASE_JUMP:", round(base_metrics["prediction_jump_mean"], 6))
print("FINETUNED_JUMP:", round(fine_metrics["prediction_jump_mean"], 6))
print("REPORT:", report_path)
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
