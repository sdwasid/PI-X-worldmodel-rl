import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_100"

sys.path.insert(0, str(OUT))

from action_converter import (
    SO101ACTActionConverter,
    NAMES,
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local/"
    / "so101_pick_place_left_to_right_final75/"
    / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file()
assert DATASET.is_file()

model = mujoco.MjModel.from_xml_path(str(SCENE))
converter = SO101ACTActionConverter(model)

print("========== B386.9.100 ACTION CONVERTER ==========")

# 测试1：单位转换。
example = np.array([
    -20.0,
    -30.0,
    40.0,
    80.0,
    10.0,
    50.0,
])

converted = converter.convert_strict(example)

assert np.allclose(
    converted[:5],
    np.deg2rad(example[:5]),
)

print("JOINT_DEG_TO_RAD: PASS")

# 测试2：夹爪候选端点映射。
a0 = example.copy()
a0[5] = 0.0

a100 = example.copy()
a100[5] = 100.0

c0 = converter.convert_strict(a0)
c100 = converter.convert_strict(a100)

assert np.isclose(
    c0[5],
    converter.ctrl_ranges[5, 0],
)

assert np.isclose(
    c100[5],
    converter.ctrl_ranges[5, 1],
)

print("GRIPPER_LINEAR_CANDIDATE: PASS")
print("GRIPPER_DIRECTION_PHYSICALLY_VERIFIED: NO")

# 测试3：已知超范围的肩关节动作被拒绝。
bad = example.copy()
bad[1] = -105.67033

try:
    converter.convert_strict(bad)
except ValueError:
    pass
else:
    raise AssertionError(
        "OUT_OF_RANGE_ACTION_ACCEPTED"
    )

print("STRICT_OUT_OF_RANGE_REJECTION: PASS")

# 测试4：非法输入。
invalid = (
    np.zeros(5),
    np.zeros(7),
    [0, 0, 0, float("nan"), 0, 50],
    [0, 0, 0, float("inf"), 0, 50],
    [0, 0, 0, 0, 0, 101],
)

for item in invalid:
    try:
        converter.convert_strict(item)
    except ValueError:
        pass
    else:
        raise AssertionError("INVALID_INPUT_ACCEPTED")

print("INVALID_INPUT_REJECTION: PASS")

# 测试5：残差零激活。
candidate = np.array([
    0.5, -0.3, 0.2, 0.1, -0.4, 0.6
])

final = converter.fuse_zero_active(
    example,
    candidate,
)

assert np.array_equal(final, example)

assert np.array_equal(
    converter.convert_strict(final),
    converted,
)

print("ZERO_ACTIVE_RESIDUAL: PASS")

# 测试6：零激活下仍拒绝非有限候选残差。
try:
    converter.fuse_zero_active(
        example,
        [0, 0, 0, float("nan"), 0, 0],
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "NONFINITE_RESIDUAL_ACCEPTED"
    )

print("NONFINITE_RESIDUAL_REJECTION: PASS")

print("\n========== FULL DATASET AUDIT ==========")

parquet = pq.ParquetFile(DATASET)

n = 0
invalid_gripper = 0

min_action = np.full(6, np.inf)
max_action = np.full(6, -np.inf)

limit_counts = np.zeros(6, dtype=int)

largest_excess = np.zeros(6, dtype=float)

for batch in parquet.iter_batches(
    batch_size=1024,
    columns=["action"],
):
    for value in batch.column(0).to_pylist():

        action = np.asarray(value, dtype=float)

        if action.shape != (6,):
            raise RuntimeError(
                f"DATASET_ACTION_SHAPE: {action.shape}"
            )

        if not np.isfinite(action).all():
            raise RuntimeError("NONFINITE_DATASET_ACTION")

        n += 1

        min_action = np.minimum(min_action, action)
        max_action = np.maximum(max_action, action)

        if not 0 <= action[5] <= 100:
            invalid_gripper += 1
            continue

        control = converter.raw_convert(action)
        valid = converter.check_limits(control)

        limit_counts += (~valid).astype(int)

        below = np.maximum(
            converter.ctrl_ranges[:, 0] - control,
            0.0,
        )

        above = np.maximum(
            control - converter.ctrl_ranges[:, 1],
            0.0,
        )

        excess = np.maximum(below, above)

        largest_excess = np.maximum(
            largest_excess,
            excess,
        )

assert n == parquet.metadata.num_rows

print("TOTAL_ROWS:", n)
print("INVALID_GRIPPER_ROWS:", invalid_gripper)

print("\n========== PER-JOINT LIMIT AUDIT ==========")

for i, name in enumerate(NAMES):
    print("\nJOINT:", name)

    print(
        "DATA_MIN:",
        round(float(min_action[i]), 6)
    )

    print(
        "DATA_MAX:",
        round(float(max_action[i]), 6)
    )

    print(
        "CTRL_MIN:",
        round(
            float(converter.ctrl_ranges[i, 0]),
            6,
        )
    )

    print(
        "CTRL_MAX:",
        round(
            float(converter.ctrl_ranges[i, 1]),
            6,
        )
    )

    print(
        "OUT_OF_RANGE_ROWS:",
        int(limit_counts[i])
    )

    print(
        "MAX_EXCESS_DEG:",
        round(
            float(np.rad2deg(largest_excess[i])),
            6,
        )
    )

dataset_fully_compatible = bool(
    invalid_gripper == 0
    and np.all(limit_counts == 0)
)

print("\n========== FINAL VERDICT ==========")
print("JOINT_DEG_TO_RAD: PASS")
print("GRIPPER_LINEAR_CANDIDATE: PASS")
print("STRICT_LIMIT_CHECK: PASS")
print("ZERO_ACTIVE_RESIDUAL: PASS")
print(
    "FULL_DATASET_WITHIN_MUJOCO_LIMITS:",
    dataset_fully_compatible
)
print("ACT_MODEL_INFERENCE_CONNECTED: NO")
print("ACT_CHECKPOINT_OUTPUT_VERIFIED: NO")
print("GRIPPER_PHYSICAL_MAPPING_VERIFIED: NO")
print("RESIDUAL_ACTION_UNITS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

report = {
    "stage": "B386.9.100",
    "scene": str(SCENE),
    "dataset": str(DATASET),
    "total_rows": n,
    "invalid_gripper_rows": invalid_gripper,
    "joint_names": list(NAMES),
    "action_min": min_action.tolist(),
    "action_max": max_action.tolist(),
    "mujoco_ctrl_ranges":
        converter.ctrl_ranges.tolist(),
    "out_of_range_rows_per_joint":
        limit_counts.tolist(),
    "max_excess_deg_per_joint":
        np.rad2deg(largest_excess).tolist(),
    "dataset_fully_compatible":
        dataset_fully_compatible,
    "gripper_mapping": (
        "linear_candidate_not_physically_verified"
    ),
    "act_checkpoint_output_verified": False,
    "residual_action_units_verified": False,
    "ppo_training_ready": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "action_mapping_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("ORIGINAL_DATASET_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT:", path)
print("B386_9_100_COMPLETE")
