import os
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

SOURCE = ROOT / "b386_8_80/wrist_limit_audit.json"
OUTPUT = ROOT / "b386_8_81/spatial_alignment.json"

assert SCENE.is_file(), SCENE
assert SOURCE.is_file(), SOURCE

report = json.loads(SOURCE.read_text(encoding="utf-8"))

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

gid = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert gid >= 0
assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

center = d.geom_xpos[gid].copy()
rotation = d.geom_xmat[gid].reshape(3, 3).copy()
half_size = m.geom_size[gid].copy()

def nearest_box_point(point):
    local = rotation.T @ (point - center)

    nearest_local = np.clip(
        local,
        -half_size,
        half_size
    )

    return center + rotation @ nearest_local

print("========== B386.8.81 SPATIAL ALIGNMENT ==========")

print(
    "OBJECT_CENTER_XYZ:",
    np.round(center, 5).tolist()
)

print(
    "OBJECT_HALF_SIZE_XYZ:",
    np.round(half_size, 5).tolist()
)

results = {}

for name in ("STATE", "ACTION"):

    row = report["results"][name]

    frame = int(row["clipped_closest_frame"])

    tip = np.asarray(
        row["clipped_closest_tip_xyz"],
        dtype=float
    )

    nearest = nearest_box_point(tip)

    offset = tip - nearest

    original_distance_cm = (
        np.linalg.norm(offset) * 100
    )

    # 仅用于假设检验：
    # 将包装物水平平移 offset[:2]，
    # 不改变高度、姿态及原始 XML。
    shifted_center = center.copy()
    shifted_center[:2] += offset[:2]

    local_shifted = (
        rotation.T @ (tip - shifted_center)
    )

    nearest_shifted_local = np.clip(
        local_shifted,
        -half_size,
        half_size
    )

    nearest_shifted = (
        shifted_center
        + rotation @ nearest_shifted_local
    )

    new_distance_cm = (
        np.linalg.norm(tip - nearest_shifted) * 100
    )

    results[name] = {
        "closest_frame": frame,
        "tip_xyz": tip.tolist(),
        "nearest_surface_xyz": nearest.tolist(),
        "offset_xyz_m": offset.tolist(),
        "original_surface_distance_cm":
            float(original_distance_cm),
        "hypothetical_xy_shift_cm":
            (offset[:2] * 100).tolist(),
        "hypothetical_target_center_xyz":
            shifted_center.tolist(),
        "distance_after_xy_shift_cm":
            float(new_distance_cm),
    }

    print(f"\n===== {name} =====")

    print("CLOSEST_FRAME:", frame)

    print(
        "TIP_XYZ:",
        np.round(tip, 5).tolist()
    )

    print(
        "NEAREST_SURFACE_XYZ:",
        np.round(nearest, 5).tolist()
    )

    print(
        "SURFACE_OFFSET_XYZ_CM:",
        np.round(offset * 100, 4).tolist()
    )

    print(
        "ORIGINAL_SURFACE_DISTANCE_CM:",
        round(original_distance_cm, 4)
    )

    print(
        "HYPOTHETICAL_XY_SHIFT_CM:",
        np.round(offset[:2] * 100, 4).tolist()
    )

    print(
        "DISTANCE_AFTER_XY_SHIFT_CM:",
        round(new_distance_cm, 4)
    )

print("\n===== FINAL REPORT =====")

for name, item in results.items():

    print(
        name,
        "CLOSEST_FRAME:",
        item["closest_frame"]
    )

    print(
        name,
        "SURFACE_OFFSET_XYZ_CM:",
        np.round(
            np.asarray(item["offset_xyz_m"]) * 100,
            4
        ).tolist()
    )

    print(
        name,
        "XY_SHIFT_HYPOTHESIS_CM:",
        np.round(
            item["hypothetical_xy_shift_cm"],
            4
        ).tolist()
    )

    print(
        name,
        "DISTANCE_AFTER_XY_SHIFT_CM:",
        round(
            item["distance_after_xy_shift_cm"],
            4
        )
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    json.dumps(
        {
            "stage": "B386.8.81",
            "object_center_xyz": center.tolist(),
            "results": results,
            "hypothetical_only": True,
            "active_scale": 0.0
        },
        indent=2
    ),
    encoding="utf-8"
)

print("\nREPORT_SAVED:", OUTPUT)

print("OBJECT_POSITION_MODIFIED: NO")
print("SCENE_XML_MODIFIED: NO")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_81_COMPLETE")
