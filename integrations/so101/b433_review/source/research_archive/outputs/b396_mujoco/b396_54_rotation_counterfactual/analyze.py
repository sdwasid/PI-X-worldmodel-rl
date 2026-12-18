import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SRC = ROOT / (
    "outputs/b396_mujoco/b396_51_rigid_motion/"
    "B396_51_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_54_rotation_counterfactual/"
    "B396_54_RESULTS.json"
)

data = json.loads(SRC.read_text(encoding="utf-8"))

assert data["model_hash_verified"] is True
assert len(data["results"]) == 2

results = []

print("========== B396.54 ROTATION COUNTERFACTUAL ==========")

for episode in data["results"]:

    summary = episode["summary"]
    records = episode["records"]

    assert len(records) == 200

    p = np.asarray(
        [r["relative_pos"] for r in records],
        dtype=float,
    )

    R = np.asarray(
        [r["relative_rot"] for r in records],
        dtype=float,
    )

    contacts = records[0]["contact_points"]

    reference_local = np.mean(
        [
            np.asarray(
                c["object_local_pos"],
                dtype=float,
            )
            for c in contacts
        ],
        axis=0,
    )

    # 原始物体中心相对平移。
    center_delta = (
        p[-1] - p[0]
    ) * 1000.0

    # 实际记录的固定物体参考点轨迹。
    actual_points = (
        p + np.einsum(
            "nij,j->ni",
            R,
            reference_local,
        )
    )

    actual_delta = (
        actual_points[-1] - actual_points[0]
    ) * 1000.0

    # 数学反事实：保持原始中心轨迹，
    # 但将物体相对旋转固定为初始姿态。
    frozen_points = (
        p + R[0] @ reference_local
    )

    frozen_delta = (
        frozen_points[-1] - frozen_points[0]
    ) * 1000.0

    # 单独计算旋转贡献。
    rotation_contribution = (
        (R[-1] - R[0]) @ reference_local
    ) * 1000.0

    assert np.allclose(
        actual_delta,
        center_delta + rotation_contribution,
        atol=1e-7,
    )

    assert np.allclose(
        frozen_delta,
        center_delta,
        atol=1e-7,
    )

    result = {
        "x_mm": summary["x_mm"],
        "center_delta_mm": center_delta.tolist(),
        "center_displacement_mm": float(
            np.linalg.norm(center_delta)
        ),
        "actual_reference_delta_mm": (
            actual_delta.tolist()
        ),
        "actual_reference_displacement_mm": float(
            np.linalg.norm(actual_delta)
        ),
        "frozen_rotation_reference_delta_mm": (
            frozen_delta.tolist()
        ),
        "frozen_rotation_reference_displacement_mm": float(
            np.linalg.norm(frozen_delta)
        ),
        "rotation_contribution_mm": (
            rotation_contribution.tolist()
        ),
    }

    results.append(result)

    print()
    print(
        f"========== X={summary['x_mm']:+.2f}mm =========="
    )

    for key, value in result.items():
        print(key.upper() + ":", value)

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.54",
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
print("========== B396.54 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.54 ROTATION COUNTERFACTUAL COMPLETE")
