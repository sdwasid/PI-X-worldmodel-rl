import json
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path("outputs/b386_mujoco/b386_9_84")

XML = ROOT / "scene_v15_shifted_wall" / (
    "scene_b386_act70_visual_v15_shifted_wall_b386_70_supportfix.xml"
)

DATA = ROOT / "b386_72" / (
    "b386_72_7_7_no_offset_control.json"
)

OUT = ROOT / "b386_72" / (
    "b386_72_7_7_17_geometry_screen.json"
)

assert XML.is_file()
assert DATA.is_file()

model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)

# 仅进行运动学前向计算，不执行动力学步进
mujoco.mj_forward(model, data)

report = json.loads(DATA.read_text())
records = report["records"]

assert len(records) == 359

def gid(name):
    i = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, f"Missing geom: {name}"
    return i

def pose_frame(r, i):
    frame = int(r.get("step", i))
    if frame == 0:
        frame = i + 1
    return frame

def rotation_matrix(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q

    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])

def half_extents(q, local_size):
    R = rotation_matrix(q)
    return np.abs(R) @ np.asarray(local_size)

def get_pose(r):
    return (
        np.asarray(r["object_xyz"], dtype=float),
        np.asarray(r["object_quaternion"], dtype=float)
    )

# --------------------------------------------------
# 1. GEOMETRY
# --------------------------------------------------

object_id = gid("b386_object_geom")

local_size = model.geom_size[object_id].copy()

wall_names = [
    "b386_visual_bin1_far",
    "b386_visual_bin2_near"
]

wall_top = max(
    data.geom_xpos[gid(n)][2] +
    model.geom_size[gid(n)][2]
    for n in wall_names
)

floor_names = [
    "b386_visual_bin1_floor",
    "b386_visual_bin2_floor"
]

floors = {}

for n in floor_names:
    i = gid(n)
    floors[n] = {
        "center": data.geom_xpos[i].copy(),
        "size": model.geom_size[i].copy()
    }

# --------------------------------------------------
# 2. KEYFRAME SCREEN
# --------------------------------------------------

wanted = [
    145, 157, 170, 186,
    188, 192, 200, 220, 240, 248
]

frame_map = {
    pose_frame(r, i): r
    for i, r in enumerate(records, 1)
}

assert all(f in frame_map for f in wanted)

MARGIN = 0.010
clearance_results = []

print("\n========== B386.72.7.7.17 ==========")
print("MUJOCO:", mujoco.__version__)
print("OBJECT_HALF_SIZE_MM:", (local_size * 1000).tolist())
print("WALL_TOP_MM:", round(wall_top * 1000, 3))
print("SAFETY_MARGIN_MM:", MARGIN * 1000)

print("\n========== A. VERTICAL LIFT SCREEN ==========")

for frame in wanted:
    r = frame_map[frame]
    pos, quat = get_pose(r)

    ext = half_extents(quat, local_size)

    required_z = wall_top + ext[2] + MARGIN
    lift = max(0.0, required_z - pos[2])

    item = {
        "frame": frame,
        "object_z_mm": float(pos[2] * 1000),
        "half_z_mm": float(ext[2] * 1000),
        "required_center_z_mm": float(required_z * 1000),
        "additional_lift_mm": float(lift * 1000),
        "projected_x_mm": float(ext[0] * 2000),
        "projected_y_mm": float(ext[1] * 2000)
    }

    clearance_results.append(item)
    print(item)

max_required_z = max(
    x["required_center_z_mm"]
    for x in clearance_results
)

max_lift = max(
    x["additional_lift_mm"]
    for x in clearance_results
)

print("\nGLOBAL CLEARANCE TARGET:")
print("OBJECT_CENTER_Z_MM:", round(max_required_z, 3))
print("MAX_ADDITIONAL_LIFT_MM:", round(max_lift, 3))

# --------------------------------------------------
# 3. FINAL FOOTPRINT
# --------------------------------------------------

print("\n========== B. CURRENT FINAL FOOTPRINT ==========")

final_pos, final_quat = get_pose(records[-1])
final_ext = half_extents(final_quat, local_size)

final_bounds = {
    "x_min_mm": float((final_pos[0]-final_ext[0])*1000),
    "x_max_mm": float((final_pos[0]+final_ext[0])*1000),
    "y_min_mm": float((final_pos[1]-final_ext[1])*1000),
    "y_max_mm": float((final_pos[1]+final_ext[1])*1000),
    "z_min_mm": float((final_pos[2]-final_ext[2])*1000),
    "z_max_mm": float((final_pos[2]+final_ext[2])*1000)
}

print("FINAL_CENTER_MM:", (final_pos*1000).round(3).tolist())
print("FINAL_HALF_EXTENTS_MM:", (final_ext*1000).round(3).tolist())
print("FINAL_BOUNDS:", final_bounds)

# --------------------------------------------------
# 4. BIN PLACEMENT CANDIDATES
# --------------------------------------------------

print("\n========== C. BIN TARGET CANDIDATES ==========")

candidates = []

for floor_name in floor_names:
    f = floors[floor_name]

    center = f["center"]
    size = f["size"]

    # 留出 3 mm 边缘安全余量
    margin_xy = 0.003

    xmin = center[0] - size[0] + margin_xy
    xmax = center[0] + size[0] - margin_xy
    ymin = center[1] - size[1] + margin_xy
    ymax = center[1] + size[1] - margin_xy

    fits_x = (
        center[0] - final_ext[0] >= xmin and
        center[0] + final_ext[0] <= xmax
    )

    fits_y = (
        center[1] - final_ext[1] >= ymin and
        center[1] + final_ext[1] <= ymax
    )

    floor_top = center[2] + size[2]

    target = np.array([
        center[0],
        center[1],
        floor_top + final_ext[2] + 0.002
    ])

    result = {
        "bin": floor_name,
        "target_xyz_mm": (target*1000).round(3).tolist(),
        "fits_x": bool(fits_x),
        "fits_y": bool(fits_y),
        "footprint_inside_floor": bool(fits_x and fits_y),
        "floor_bounds_mm": [
            round(xmin*1000, 3),
            round(xmax*1000, 3),
            round(ymin*1000, 3),
            round(ymax*1000, 3)
        ]
    }

    candidates.append(result)
    print(result)

# --------------------------------------------------
# 5. BIN GAP
# --------------------------------------------------

print("\n========== D. BIN GAP ==========")

w1 = data.geom_xpos[gid("b386_visual_bin1_far")]
w2 = data.geom_xpos[gid("b386_visual_bin2_near")]

s1 = model.geom_size[gid("b386_visual_bin1_far")]
s2 = model.geom_size[gid("b386_visual_bin2_near")]

gap = (
    (w2[1]-s2[1]) -
    (w1[1]+s1[1])
)

print("BIN1_FAR_INNER_Y_MM:", (w1[1]+s1[1])*1000)
print("BIN2_NEAR_INNER_Y_MM:", (w2[1]-s2[1])*1000)
print("CLEAR_GAP_MM:", round(gap*1000, 3))
print("OBJECT_PROJECTED_WIDTH_Y_MM:", round(final_ext[1]*2000, 3))

# --------------------------------------------------
# 6. REPORT
# --------------------------------------------------

result = {
    "stage": "B386.72.7.7.17",
    "mujoco_version": mujoco.__version__,
    "object_local_half_size_m": local_size.tolist(),
    "wall_top_mm": float(wall_top*1000),
    "clearance_margin_mm": 10.0,
    "keyframe_clearance": clearance_results,
    "global_clearance_target_mm": float(max_required_z),
    "max_additional_lift_mm": float(max_lift),
    "final_pose": {
        "position_mm": (final_pos*1000).tolist(),
        "half_extents_mm": (final_ext*1000).tolist(),
        "bounds": final_bounds
    },
    "bin_candidates": candidates,
    "bin_gap_mm": float(gap*1000),
    "xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0
}

OUT.write_text(
    json.dumps(result, indent=2, ensure_ascii=False)
)

check = json.loads(OUT.read_text())

assert check["stage"] == "B386.72.7.7.17"
assert len(check["keyframe_clearance"]) == len(wanted)
assert len(check["bin_candidates"]) == 2

print("\n========== FINAL ==========")
print("GEOMETRY_SCREEN: PASS")
print("JSON_WRITE_READ: PASS")
print("REPORT:", OUT)
print("MJ_FORWARD_ONLY: YES")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_72_7_7_17_COMPLETE")
