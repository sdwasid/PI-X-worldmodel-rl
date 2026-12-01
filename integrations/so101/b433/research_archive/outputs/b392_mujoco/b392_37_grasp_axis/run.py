import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")

SOURCE = ROOT / (
    "b392_mujoco/b392_36_geometry_audit/"
    "B392_36_RESULTS.json"
)

OUT = ROOT / "b392_mujoco/b392_37_grasp_axis"
OUT.mkdir(parents=True, exist_ok=True)

data = json.loads(SOURCE.read_text())

records = data["tip_motion"]

assert len(records) >= 2

results = []

print("=" * 72)
print("B392.37 GRASP AXIS ANALYSIS")
print("=" * 72)

for r in records:

    angle = r["angle_deg"]

    fixed = np.asarray(
        r["fixed_center_local_mm"],
        dtype=float
    )

    moving = np.asarray(
        r["moving_center_local_mm"],
        dtype=float
    )

    vector = moving - fixed

    xy = vector[:2]

    xy_norm = np.linalg.norm(xy)

    if xy_norm < 1e-9:
        continue

    axis = xy / xy_norm

    # Undirected axis: +axis and -axis are
    # equivalent for antipodal grasp analysis.
    angle_x = np.degrees(
        np.arccos(
            np.clip(abs(axis[0]), 0, 1)
        )
    )

    angle_y = np.degrees(
        np.arccos(
            np.clip(abs(axis[1]), 0, 1)
        )
    )

    alignment = (
        "X_AXIS"
        if angle_x <= angle_y
        else "Y_AXIS"
    )

    result = {
        "angle_deg": angle,
        "grasp_axis_xy": axis.tolist(),
        "angle_to_x_deg": float(angle_x),
        "angle_to_y_deg": float(angle_y),
        "nearest_object_axis": alignment,
        "tip_distance_mm": float(
            np.linalg.norm(vector)
        )
    }

    results.append(result)

    print(
        f"GRIPPER={angle:02d}deg",
        f"AXIS={np.round(axis, 4).tolist()}",
        f"ANGLE_X={angle_x:.2f}deg",
        f"ANGLE_Y={angle_y:.2f}deg",
        f"NEAREST={alignment}"
    )

# Use the open configuration as the primary
# geometric reference.
reference = results[0]

recommended_rotation = min(
    reference["angle_to_x_deg"],
    reference["angle_to_y_deg"]
)

output = OUT / "B392_37_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.37",
            "results": results,
            "reference_angle_deg":
                reference["angle_deg"],
            "reference_axis":
                reference["nearest_object_axis"],
            "reference_alignment_error_deg":
                recommended_rotation,
            "grasp_axis_analysis_only": True,
            "ik_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")

print(
    "REFERENCE_GRIPPER_ANGLE:",
    reference["angle_deg"]
)

print(
    "REFERENCE_AXIS:",
    reference["nearest_object_axis"]
)

print(
    "REFERENCE_ALIGNMENT_ERROR_DEG:",
    round(recommended_rotation, 4)
)

print("GRASP_AXIS_ANALYSIS_ONLY: True")
print("IK_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.37 COMPLETE")
