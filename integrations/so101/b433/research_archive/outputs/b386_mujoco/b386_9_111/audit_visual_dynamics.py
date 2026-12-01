import os
import json
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for k in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(k), k

HOME = Path.home()

ROOT = HOME / (
    "Projects/SO101-ACT-Residual-PPO/"
    "outputs/b386_mujoco"
)

SRC = ROOT / "b386_9_110"
OUT = ROOT / "b386_9_111"
OUT.mkdir(parents=True, exist_ok=True)

report = json.loads(
    (SRC / "visual_closed_loop_report.json")
    .read_text(encoding="utf-8")
)

previous = json.loads(
    (ROOT / "b386_9_104/act70_real_inference_report.json")
    .read_text(encoding="utf-8")
)

assert report["stage"] == "B386.9.110"
assert report["active_scale"] == 0.0

records = report["records"]

assert len(records) == 2
assert all(r["status"] == "EXECUTED" for r in records)

print("========== B386.9.111 DYNAMIC AUDIT ==========")

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

previous_q = np.zeros(5)
movement_records = []

for r in records:
    current_q = np.asarray(
        r["joint_after_deg"], dtype=float
    )

    assert current_q.shape == (5,)
    assert np.isfinite(current_q).all()

    delta = current_q - previous_q

    movement_records.append({
        "decision": r["decision"],
        "actual_delta_deg": delta.tolist(),
        "max_abs_delta_deg": float(
            np.max(np.abs(delta))
        ),
        "exceeds_2deg": bool(
            np.any(np.abs(delta) > 2.0)
        ),
    })

    print("\nDECISION:", r["decision"])
    print(
        "ACTUAL_JOINT_DELTA_DEG:",
        np.round(delta, 5).tolist()
    )
    print(
        "MAX_ABS_DELTA_DEG:",
        round(float(np.max(np.abs(delta))), 5)
    )
    print(
        "ACTUAL_MOVEMENT_EXCEEDS_2DEG:",
        bool(np.any(np.abs(delta) > 2.0))
    )

    previous_q = current_q

all_deltas = np.array([
    r["actual_delta_deg"]
    for r in movement_records
])

print("\n========== PER-JOINT MOVEMENT ==========")

for i, name in enumerate(names):
    print(
        name,
        "MAX_ABS_DECISION_DELTA_DEG:",
        round(float(np.max(
            np.abs(all_deltas[:, i])
        )), 5)
    )

print("\n========== REAL DATASET ==========")

dataset_root = Path(previous["dataset"])

assert dataset_root.is_dir(), dataset_root

dataset = LeRobotDataset(
    repo_id="local/" + dataset_root.name,
    root=dataset_root,
)

print("DATASET:", dataset_root)
print("DATASET_LENGTH:", len(dataset))

indices = [0, 7692, 15384]

real_stats = {
    "front": [],
    "wrist": [],
}

def stats(arr):
    arr = np.asarray(arr, dtype=np.float64)

    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }

for index in indices:
    assert index < len(dataset)

    sample = dataset[index]

    for camera in ("front", "wrist"):
        key = f"observation.images.{camera}"

        tensor = sample[key]

        assert tuple(tensor.shape) == (3, 480, 640)

        arr = tensor.numpy()

        assert np.isfinite(arr).all()

        # LeRobot返回RGB浮点图像，通常范围[0,1]。
        assert arr.min() >= -1e-5
        assert arr.max() <= 1.00001

        arr = np.transpose(arr, (1, 2, 0)) * 255.0

        real_stats[camera].append(stats(arr))

print("\n========== VISUAL DISTRIBUTION ==========")

visual_report = {}

for camera in ("front", "wrist"):
    sim_stats = []

    for decision in (0, 1):
        path = SRC / f"{camera}_step_{decision}.png"

        assert path.is_file(), path

        img = np.asarray(
            Image.open(path).convert("RGB")
        )

        assert img.shape == (480, 640, 3)

        sim_stats.append(stats(img))

    real_means = [
        x["mean"] for x in real_stats[camera]
    ]
    real_stds = [
        x["std"] for x in real_stats[camera]
    ]

    sim_means = [
        x["mean"] for x in sim_stats
    ]
    sim_stds = [
        x["std"] for x in sim_stats
    ]

    result = {
        "real_sample_indices": indices,
        "real_stats": real_stats[camera],
        "sim_stats": sim_stats,
        "real_mean_avg": float(np.mean(real_means)),
        "real_std_avg": float(np.mean(real_stds)),
        "sim_mean_avg": float(np.mean(sim_means)),
        "sim_std_avg": float(np.mean(sim_stds)),
        "mean_difference": float(
            np.mean(sim_means) - np.mean(real_means)
        ),
        "std_difference": float(
            np.mean(sim_stds) - np.mean(real_stds)
        ),
    }

    visual_report[camera] = result

    print(f"\nCAMERA: {camera}")
    print(
        "REAL_PIXEL_MEAN:",
        round(result["real_mean_avg"], 4)
    )
    print(
        "SIM_PIXEL_MEAN:",
        round(result["sim_mean_avg"], 4)
    )
    print(
        "REAL_PIXEL_STD:",
        round(result["real_std_avg"], 4)
    )
    print(
        "SIM_PIXEL_STD:",
        round(result["sim_std_avg"], 4)
    )
    print(
        "MEAN_DIFFERENCE:",
        round(result["mean_difference"], 4)
    )
    print(
        "STD_DIFFERENCE:",
        round(result["std_difference"], 4)
    )

initial_sim_gripper_state = float(
    records[0]["state"][5]
)

print("\n========== OBSERVATION CHECK ==========")

print(
    "INITIAL_SIM_GRIPPER_STATE:",
    round(initial_sim_gripper_state, 5)
)

print("GRIPPER_MAPPING_PHYSICALLY_VERIFIED: NO")

print("\n========== FINAL VERDICT ==========")

movement_exceeded = bool(
    np.any(np.abs(all_deltas) > 2.0)
)

print("VISUAL_DATA_AUDIT: COMPLETE")
print("DYNAMIC_MOVEMENT_AUDIT: COMPLETE")
print(
    "ACTUAL_MOVEMENT_EXCEEDED_2DEG:",
    movement_exceeded
)
print("VISUAL_DOMAIN_ALIGNMENT_VERIFIED: NO")
print("ACTUAL_MOTION_LIMIT_GUARD_VERIFIED: NO")
print("GRIPPER_PHYSICAL_MAPPING_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

result = {
    "stage": "B386.9.111",
    "movement": movement_records,
    "movement_exceeded_2deg": movement_exceeded,
    "visual": visual_report,
    "initial_sim_gripper_state":
        initial_sim_gripper_state,
    "camera_domain_alignment_verified": False,
    "actual_motion_limit_guard_verified": False,
    "gripper_physical_mapping_verified": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "visual_dynamics_audit.json"

path.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("\n========== SAFETY ==========")
print("ACT_INFERENCE_EXECUTED: NO")
print("MUJOCO_PHYSICS_EXECUTED: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_111_COMPLETE")
