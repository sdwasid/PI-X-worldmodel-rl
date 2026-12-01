import json
import hashlib
import numpy as np
import mujoco

from pathlib import Path

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

OUT = Path(
    "outputs/b386_mujoco/b386_9_181_7_8/"
    "target_contract.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# 仅计算静态模型位置，不执行物理步进。
mujoco.mj_forward(model, data)

def gid(name):
    i = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, name
    return int(i)

def sid(name):
    i = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, name
    )
    assert i >= 0, name
    return int(i)

object_id = gid("b386_object_geom")
floor_id = gid("b386_visual_bin2_floor")
target_id = sid("b386_target")

obj_size = model.geom_size[object_id].copy()
obj_pos = data.geom_xpos[object_id].copy()
obj_rot = data.geom_xmat[object_id].reshape(3, 3).copy()

floor_size = model.geom_size[floor_id].copy()
floor_pos = data.geom_xpos[floor_id].copy()

target = data.site_xpos[target_id].copy()

# 计算物体在当前姿态下的垂直支撑半径。
vertical_half_extent = float(
    np.sum(np.abs(obj_rot[2, :]) * obj_size)
)

floor_top = float(floor_pos[2] + floor_size[2])

# 轴对齐 Bin2 地板边界。
floor_x_min = floor_pos[0] - floor_size[0]
floor_x_max = floor_pos[0] + floor_size[0]
floor_y_min = floor_pos[1] - floor_size[1]
floor_y_max = floor_pos[1] + floor_size[1]

# 轴对齐姿态下的物体水平半尺寸。
horizontal_extent = np.abs(obj_rot[:2, :]) @ obj_size

valid_x = (
    floor_x_min + horizontal_extent[0],
    floor_x_max - horizontal_extent[0],
)
valid_y = (
    floor_y_min + horizontal_extent[1],
    floor_y_max - horizontal_extent[1],
)

place_xyz = np.array([
    target[0],
    target[1],
    floor_top + vertical_half_extent
])

xy_inside = (
    valid_x[0] <= place_xyz[0] <= valid_x[1]
    and valid_y[0] <= place_xyz[1] <= valid_y[1]
)

result = {
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED_HASH,
    "target_marker_xyz": target.tolist(),
    "bin2_floor_top_m": floor_top,
    "object_geometry_size_m": obj_size.tolist(),
    "object_vertical_half_extent_m": vertical_half_extent,
    "candidate_object_center_xyz": place_xyz.tolist(),
    "marker_to_object_z_offset_m": float(
        target[2] - place_xyz[2]
    ),
    "bin2_valid_center_x_m": list(valid_x),
    "bin2_valid_center_y_m": list(valid_y),
    "target_xy_inside_bin2": bool(xy_inside),
    "placement_orientation_assumption": "current compiled object orientation",
    "physical_dimensions_verified": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n========== B386.9.181.7.8 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TARGET_MARKER:", target)
print("BIN2_FLOOR_TOP:", floor_top)
print("OBJECT_VERTICAL_HALF_EXTENT:", vertical_half_extent)
print("CANDIDATE_PLACE_CENTER:", place_xyz)
print("TARGET_XY_INSIDE_BIN2:", xy_inside)
print("VALID_X:", valid_x)
print("VALID_Y:", valid_y)
print("REPORT:", OUT)
print("\nXML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("\nB386_9_181_7_8_COMPLETE")
