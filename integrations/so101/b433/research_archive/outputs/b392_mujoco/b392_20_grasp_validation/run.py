import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_20_grasp_validation")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = Path(
    "outputs/b392_mujoco/"
    "b392_19_height_constrained/"
    "B392_19_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())

q = np.asarray(
    previous["best"]["q_deg"],
    dtype=float
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[qids] = np.deg2rad(q)
d.qpos[oq:oq+3] = xyz
d.qpos[oq+3:oq+7] = quat

mujoco.mj_forward(m, d)

object_center = d.geom_xpos[og].copy()
object_rot = d.geom_xmat[og].reshape(3, 3)
half = m.geom_size[og].copy()

fixed = []
moving = []

for gid in range(m.ngeom):

    name = (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        )
        or f"geom_{gid}"
    )

    if name.startswith("fixed_jaw_sph_tip"):
        fixed.append(d.geom_xpos[gid].copy())

    if name.startswith("moving_jaw_sph_tip"):
        moving.append(d.geom_xpos[gid].copy())

assert len(fixed) == 3
assert len(moving) == 3

fixed_center = np.mean(fixed, axis=0)
moving_center = np.mean(moving, axis=0)

jaw_center = 0.5 * (
    fixed_center + moving_center
)

jaw_vector = moving_center - fixed_center

jaw_distance_mm = (
    np.linalg.norm(jaw_vector) * 1000
)

jaw_height_diff_mm = (
    abs(jaw_vector[2]) * 1000
)

fixed_local = (
    object_rot.T
    @ (fixed_center - object_center)
)

moving_local = (
    object_rot.T
    @ (moving_center - object_center)
)

jaw_center_local = (
    object_rot.T
    @ (jaw_center - object_center)
)

# Determine whether the two jaw centers straddle
# the object along at least one horizontal axis.
straddle_x = bool(
    fixed_local[0] < -half[0]
    and moving_local[0] > half[0]
    or
    moving_local[0] < -half[0]
    and fixed_local[0] > half[0]
)

straddle_y = bool(
    fixed_local[1] < -half[1]
    and moving_local[1] > half[1]
    or
    moving_local[1] < -half[1]
    and fixed_local[1] > half[1]
)

straddle = straddle_x or straddle_y

object_top = (
    object_center[2] + half[2]
)

lowest_tip = min(
    min(p[2] for p in fixed),
    min(p[2] for p in moving)
)

clearance_mm = (
    lowest_tip - object_top
) * 1000

xy_error_mm = (
    np.linalg.norm(
        jaw_center[:2]
        - object_center[:2]
    ) * 1000
)

print("=" * 76)
print("B392.20 GRASP GEOMETRY VALIDATION")
print("=" * 76)

print("Q_DEG:", q.tolist())

print("\n========== OBJECT ==========")
print(
    "OBJECT_CENTER:",
    object_center.tolist()
)
print(
    "OBJECT_HALF_SIZE_MM:",
    (half * 1000).tolist()
)

print("\n========== JAWS ==========")
print(
    "FIXED_LOCAL_MM:",
    (fixed_local * 1000).tolist()
)
print(
    "MOVING_LOCAL_MM:",
    (moving_local * 1000).tolist()
)
print(
    "JAW_CENTER_LOCAL_MM:",
    (jaw_center_local * 1000).tolist()
)

print("\n========== METRICS ==========")
print(
    "JAW_DISTANCE_MM:",
    jaw_distance_mm
)
print(
    "HEIGHT_DIFF_MM:",
    jaw_height_diff_mm
)
print(
    "XY_ERROR_MM:",
    xy_error_mm
)
print(
    "TIP_CLEARANCE_MM:",
    clearance_mm
)

print("\n========== STRADDLE ==========")
print("STRADDLE_X:", straddle_x)
print("STRADDLE_Y:", straddle_y)
print("STRADDLE_ANY:", straddle)

geometry_ready = bool(
    straddle
    and jaw_height_diff_mm <= 5.0
    and xy_error_mm <= 5.0
    and 8.0 <= clearance_mm <= 25.0
)

print("\n========== SUMMARY ==========")
print("GEOMETRY_READY:", geometry_ready)
print("PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")

output = OUT / "B392_20_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.20",
        "q_deg": q.tolist(),
        "fixed_local_mm": (
            fixed_local * 1000
        ).tolist(),
        "moving_local_mm": (
            moving_local * 1000
        ).tolist(),
        "jaw_center_local_mm": (
            jaw_center_local * 1000
        ).tolist(),
        "jaw_distance_mm": jaw_distance_mm,
        "height_diff_mm": jaw_height_diff_mm,
        "xy_error_mm": xy_error_mm,
        "tip_clearance_mm": clearance_mm,
        "straddle_x": straddle_x,
        "straddle_y": straddle_y,
        "straddle_any": straddle,
        "geometry_ready": geometry_ready,
        "path_verified": False,
        "dynamic_grasp_verified": False,
        "active_scale": 0.0,
        "hardware_connected": False
    }, indent=2, ensure_ascii=False)
)

print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.20 COMPLETE")
