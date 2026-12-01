import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import mujoco

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

HOME = Path.home()

ROOT = (
    HOME / "Projects/SO101-ACT-Residual-PPO"
    / "outputs/b386_mujoco"
)

OUT = ROOT / "b386_9_106"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / (
    "b386_9_104/act70_real_inference_report.json"
)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

CONVERTER_DIR = ROOT / "b386_9_100"
sys.path.insert(0, str(CONVERTER_DIR))

from action_converter import (
    SO101ACTActionConverter,
    NAMES,
)

assert SOURCE.is_file()
assert SCENE.is_file()

previous = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

assert previous["act_inference_pass"] is True
assert previous["real_images_used"] is True
assert previous["active_scale"] == 0.0

CKPT = Path(previous["checkpoint"])
DATASET_ROOT = Path(previous["dataset"])

assert CKPT.is_dir()
assert DATASET_ROOT.is_dir()

print("========== B386.9.106 ==========", flush=True)

print("CHECKPOINT:", CKPT, flush=True)
print("DATASET:", DATASET_ROOT, flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("DEVICE:", device, flush=True)

dataset = LeRobotDataset(
    repo_id="local/" + DATASET_ROOT.name,
    root=DATASET_ROOT,
)

print("DATASET_LENGTH:", len(dataset), flush=True)

model = mujoco.MjModel.from_xml_path(str(SCENE))
converter = SO101ACTActionConverter(model)

print("\n========== LOAD ACT70 ==========", flush=True)

policy = ACTPolicy.from_pretrained(
    str(CKPT),
    local_files_only=True,
)

policy = policy.to(device)
policy.eval()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=str(CKPT),
    preprocessor_overrides={
        "device_processor": {"device": device}
    },
)

print("ACT70_MODEL_LOADED: PASS", flush=True)
print("PREPROCESSOR_LOADED: PASS", flush=True)
print("POSTPROCESSOR_LOADED: PASS", flush=True)

# 全数据集均匀抽取8帧。
# 本轮是接口兼容性抽样检查，不是成功率评测。
indices = np.linspace(
    0,
    len(dataset) - 1,
    8,
    dtype=int,
).tolist()

print("SAMPLE_INDICES:", indices, flush=True)

predictions = []
references = []
valid_masks = []
records = []

keys = (
    "observation.state",
    "observation.images.front",
    "observation.images.wrist",
)

print("\n========== MULTIFRAME INFERENCE ==========", flush=True)

for count, index in enumerate(indices, start=1):

    sample = dataset[index]

    for key in (*keys, "action"):
        assert key in sample, f"MISSING_KEY: {key}"
        assert torch.isfinite(sample[key]).all()

    assert sample["observation.state"].shape == (6,)
    assert sample["action"].shape == (6,)

    assert sample["observation.images.front"].shape == (
        3, 480, 640
    )

    assert sample["observation.images.wrist"].shape == (
        3, 480, 640
    )

    # 每帧独立推理，避免ACT的Action Chunk缓存
    # 使后续测试样本直接复用上一帧预测。
    policy.reset()

    batch = {
        key: sample[key].unsqueeze(0)
        for key in keys
    }

    processed = preprocessor(batch)

    with torch.inference_mode():
        action_normalized = policy.select_action(
            processed
        )

        action_final = postprocessor(
            action_normalized
        )

    if isinstance(action_final, dict):
        action_final = action_final["action"]

    predicted = (
        action_final.detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(float)
    )

    reference = (
        sample["action"]
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(float)
    )

    assert predicted.shape == (6,)
    assert reference.shape == (6,)
    assert np.isfinite(predicted).all()
    assert np.isfinite(reference).all()

    # 转换器必须检查夹爪是否位于0~100。
    # 若夹爪预测越界，如实记录，不静默裁剪。
    gripper_valid = bool(
        0 <= predicted[5] <= 100
    )

    if gripper_valid:
        control = converter.raw_convert(predicted)
        valid = converter.check_limits(control)
    else:
        control = np.full(6, np.nan)
        valid = np.array(
            [False] * 6,
            dtype=bool,
        )

    predictions.append(predicted)
    references.append(reference)
    valid_masks.append(valid)

    record = {
        "sample_index": index,
        "predicted": predicted.tolist(),
        "reference": reference.tolist(),
        "absolute_error": np.abs(
            predicted - reference
        ).tolist(),
        "gripper_valid": gripper_valid,
        "mujoco_control_rad": [
            float(x) if np.isfinite(x) else None
            for x in control
        ],
        "within_limits": valid.tolist(),
        "all_limits_pass": bool(valid.all()),
    }

    records.append(record)

    print(
        f"\nSAMPLE {count}/8 INDEX={index}",
        flush=True,
    )

    print(
        "PREDICTED:",
        np.round(predicted, 4).tolist(),
        flush=True,
    )

    print(
        "REFERENCE:",
        np.round(reference, 4).tolist(),
        flush=True,
    )

    print(
        "WITHIN_LIMITS:",
        valid.tolist(),
        flush=True,
    )

    print(
        "STRICT_LIMIT_PASS:",
        bool(valid.all()),
        flush=True,
    )

predictions = np.stack(predictions)
references = np.stack(references)
valid_masks = np.stack(valid_masks)

error = np.abs(predictions - references)

mae = error.mean(axis=0)
max_error = error.max(axis=0)

out_of_range = (~valid_masks).sum(axis=0)

total_invalid = int(
    (~valid_masks.all(axis=1)).sum()
)

print("\n========== PER-JOINT SUMMARY ==========", flush=True)

for i, name in enumerate(NAMES):
    print(
        name,
        "MAE:",
        round(float(mae[i]), 5),
        "MAX_ERROR:",
        round(float(max_error[i]), 5),
        "OUT_OF_RANGE_SAMPLES:",
        int(out_of_range[i]),
        flush=True,
    )

print("\n========== LIMIT SUMMARY ==========", flush=True)

print("TOTAL_SAMPLES:", len(indices), flush=True)

print(
    "VALID_SAMPLES:",
    len(indices) - total_invalid,
    flush=True,
)

print(
    "OUT_OF_RANGE_SAMPLES:",
    total_invalid,
    flush=True,
)

print(
    "ALL_SAMPLED_ACTIONS_WITHIN_LIMITS:",
    total_invalid == 0,
    flush=True,
)

# 只验证零激活，不下发PPO残差。
assert os.environ["ACTIVE_SCALE"] == "0.0"

print("ZERO_ACTIVE_SCALE: PASS", flush=True)

report = {
    "stage": "B386.9.106",
    "checkpoint": str(CKPT),
    "dataset": str(DATASET_ROOT),
    "device": device,
    "sample_indices": indices,
    "records": records,
    "mae_per_joint": mae.tolist(),
    "max_error_per_joint": max_error.tolist(),
    "out_of_range_per_joint": out_of_range.tolist(),
    "total_invalid_samples": total_invalid,
    "all_sampled_actions_within_limits":
        total_invalid == 0,
    "sampling_strategy": "8_uniform_indices",
    "independent_policy_reset_per_sample": True,
    "real_dual_camera_data": True,
    "native_processors_used": True,
    "gripper_mapping_physically_verified": False,
    "full_dataset_act_inference_verified": False,
    "act_mujoco_closed_loop_verified": False,
    "mujoco_action_dispatched": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "act70_multiframe_report.json"

path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========", flush=True)

print("ACT70_REAL_MULTIFRAME_INFERENCE: PASS", flush=True)
print("DUAL_CAMERA_INPUT: PASS", flush=True)
print("ACTION_OUTPUT_6D_FINITE: PASS", flush=True)
print("MUJOCO_LIMIT_AUDIT: COMPLETE", flush=True)
print("ACT_MUJOCO_CLOSED_LOOP_VERIFIED: NO", flush=True)
print("PPO_TRAINING_READY: NO", flush=True)
print("PPO_TRAINING: NO", flush=True)
print("REAL_ROBOT_CONNECTION: NO", flush=True)
print("TORQUE_ENABLE: NO", flush=True)
print("ACTIVE_SCALE: 0.0", flush=True)
print("REPORT:", path, flush=True)
print("B386_9_106_COMPLETE", flush=True)
