import os
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SRC = ROOT / (
    "outputs/b396_mujoco/b396_51_rigid_motion/"
    "B396_51_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_53_screw_axis/"
    "B396_53_RESULTS.json"
)

data = json.loads(SRC.read_text(encoding="utf-8"))

assert data["model_hash_verified"] is True
assert len(data["results"]) == 2

results = []

print("========== B396.53 SCREW AXIS ANALYSIS ==========")

for episode in data["results"]:

    summary = episode["summary"]
    records = episode["records"]

    assert len(records) == 200

    positions = np.asarray(
        [r["relative_pos"] for r in records],
        dtype=float,
    )

    rotations = np.asarray(
        [r["relative_rot"] for r in records],
        dtype=float,
    )

    contacts = records[0]["contact_points"]

    reference_object = np.mean(
        [
            np.asarray(p["object_local_pos"], dtype=float)
            for p in contacts
        ],
        axis=0,
    )

    # 固定参考点在每一帧夹爪坐标系中的位置。
    reference_positions = (
        positions
        + np.einsum(
            "nij,j->ni",
            rotations,
            reference_object,
        )
    )

    axes = []
    angles = []
    axis_distances_mm = []
    axial_translations_mm = []

    for i in range(1, len(records)):

        R0 = rotations[i - 1]
        R1 = rotations[i]

        p0 = positions[i - 1]
        p1 = positions[i]

        # 从前一帧到后一帧的刚体增量变换，
        # 表达在夹爪坐标系中。
        R_delta = R1 @ R0.T

        t_delta = p1 - R_delta @ p0

        rotvec = Rotation.from_matrix(
            R_delta
        ).as_rotvec()

        angle = float(np.linalg.norm(rotvec))

        if angle < 1e-10:
            continue

        axis = rotvec / angle

        # 轴向平移。
        axial = float(np.dot(axis, t_delta))

        # 垂直于轴的平移分量。
        t_perp = t_delta - axial * axis

        # 求解螺旋轴上一点q：
        # (I - R_delta) q = t_perp
        A = np.eye(3) - R_delta

        q = np.linalg.lstsq(
            np.vstack([A, axis]),
            np.concatenate([t_perp, [0.0]]),
            rcond=None,
        )[0]

        ref = reference_positions[i - 1]

        distance = np.linalg.norm(
            np.cross(ref - q, axis)
        )

        axes.append(axis)
        angles.append(np.rad2deg(angle))
        axis_distances_mm.append(distance * 1000.0)
        axial_translations_mm.append(axial * 1000.0)

    axes = np.asarray(axes)
    angles = np.asarray(angles)
    axis_distances_mm = np.asarray(axis_distances_mm)
    axial_translations_mm = np.asarray(axial_translations_mm)

    assert len(angles) > 0

    # 统一旋转轴符号，以便计算方向一致性。
    reference_axis = axes[0]

    aligned_axes = axes.copy()

    for i in range(len(aligned_axes)):
        if np.dot(aligned_axes[i], reference_axis) < 0:
            aligned_axes[i] *= -1

    mean_axis = aligned_axes.mean(axis=0)
    mean_axis /= np.linalg.norm(mean_axis)

    axis_consistency = np.abs(
        aligned_axes @ mean_axis
    )

    result = {
        "x_mm": summary["x_mm"],
        "steps_analyzed": len(angles),
        "mean_axis": mean_axis.tolist(),
        "axis_alignment_mean": float(
            axis_consistency.mean()
        ),
        "step_rotation_deg_mean": float(
            angles.mean()
        ),
        "step_rotation_deg_max": float(
            angles.max()
        ),
        "axis_distance_mm_mean": float(
            axis_distances_mm.mean()
        ),
        "axis_distance_mm_max": float(
            axis_distances_mm.max()
        ),
        "axial_translation_mm_mean": float(
            axial_translations_mm.mean()
        ),
        "axial_translation_mm_abs_mean": float(
            np.abs(axial_translations_mm).mean()
        ),
    }

    results.append(result)

    print()
    print(
        f"========== X={summary['x_mm']:+.2f}mm =========="
    )

    for key, value in result.items():
        print(
            key.upper() + ":",
            value,
        )

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.53",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.53 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.53 SCREW AXIS ANALYSIS COMPLETE")
