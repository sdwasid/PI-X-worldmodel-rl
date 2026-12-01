import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"

V6 = BASE / "scene_b386_act70_visual_v6.xml"
V7 = BASE / "scene_b386_act70_visual_v7.xml"

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_8_83")

assert V6.is_file()
assert DATA.is_file()

SHIFT = np.array([0.0, 0.034054, 0.0])

print("========== B386.8.83 CREATE V7 ==========")

# 读取 V6 中物体的实际位置。
m6 = mujoco.MjModel.from_xml_path(str(V6))
d6 = mujoco.MjData(m6)

mujoco.mj_resetData(m6, d6)
mujoco.mj_forward(m6, d6)

bid6 = mujoco.mj_name2id(
    m6, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)
assert bid6 >= 0

old_position = d6.xpos[bid6].copy()
expected_position = old_position + SHIFT

# 创建独立场景，避免修改 V6。
tree = ET.parse(V6)
root = tree.getroot()

body = root.find(".//body[@name='b386_object']")
assert body is not None, "OBJECT_BODY_NOT_FOUND"

old_xml_pos = np.fromstring(
    body.get("pos", ""), sep=" "
)

assert old_xml_pos.shape == (3,)
assert np.allclose(old_xml_pos, old_position, atol=1e-5)

new_xml_pos = old_xml_pos + SHIFT

if not V7.exists():
    body.set(
        "pos",
        " ".join(f"{v:.12g}" for v in new_xml_pos)
    )
    tree.write(
        V7,
        encoding="utf-8",
        xml_declaration=True
    )
    print("V7_CREATED: YES")
else:
    existing = ET.parse(V7).getroot()
    existing_body = existing.find(
        ".//body[@name='b386_object']"
    )

    assert existing_body is not None

    existing_pos = np.fromstring(
        existing_body.get("pos", ""), sep=" "
    )

    assert np.allclose(
        existing_pos,
        new_xml_pos,
        atol=1e-6
    ), "EXISTING_V7_POSITION_MISMATCH"

    print("V7_ALREADY_EXISTS: VERIFIED")

m = mujoco.MjModel.from_xml_path(str(V7))
d = mujoco.MjData(m)

assert m.nu == m6.nu
assert m.nq == m6.nq
assert m.nv == m6.nv

def mid(kind, name):
    value = mujoco.mj_name2id(m, kind, name)
    assert value >= 0, name
    return int(value)

obj_id = mid(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

cam_id = mid(
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

base_id = mid(
    mujoco.mjtObj.mjOBJ_BODY,
    "base"
)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mid(mujoco.mjtObj.mjOBJ_JOINT, x)
    for x in names
]

aids = [
    mid(mujoco.mjtObj.mjOBJ_ACTUATOR, x)
    for x in names
]

qids = [
    int(m.jnt_qposadr[x])
    for x in jids
]

# 获取 Episode 27 第一个真实状态。
columns = ["episode_index", "observation.state"]

if "frame_index" in pq.read_schema(DATA).names:
    columns.append("frame_index")

table = pq.read_table(DATA, columns=columns)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

indices = np.flatnonzero(eps == 27)
assert len(indices) > 0

if "frame_index" in columns:
    frames = np.asarray(
        table["frame_index"].to_numpy(),
        dtype=int
    )
    indices = indices[np.argsort(frames[indices])]

state = np.asarray(
    table["observation.state"][
        int(indices[0])
    ].as_py(),
    dtype=float
)

mujoco.mj_resetData(m, d)

d.qpos[qids[:5]] = np.deg2rad(state[:5])

lo, hi = m.actuator_ctrlrange[aids[5]]

d.qpos[qids[5]] = (
    lo + np.clip(state[5], 0, 100) / 100 * (hi - lo)
)

d.ctrl[aids] = d.qpos[qids]

mujoco.mj_forward(m, d)

initial_obj = d.xpos[obj_id].copy()

assert np.allclose(
    initial_obj,
    expected_position,
    atol=1e-5
), "OBJECT_POSITION_MISMATCH"

def is_robot_body(bid):
    bid = int(bid)
    while bid > 0:
        if bid == base_id:
            return True
        bid = int(m.body_parentid[bid])
    return False

robot_geoms = {
    i for i in range(m.ngeom)
    if is_robot_body(m.geom_bodyid[i])
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == obj_id
}

def robot_object_penetrations():
    events = []

    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)

        touching = (
            (g1 in robot_geoms and g2 in object_geoms)
            or
            (g2 in robot_geoms and g1 in object_geoms)
        )

        if touching and c.dist < -0.0005:
            events.append(
                round(-float(c.dist) * 1000, 4)
            )

    return events

initial_collision = robot_object_penetrations()

# 检查腕部相机的目标中心投影。
R = d.cam_xmat[cam_id].reshape(3, 3)
local = R.T @ (
    d.xpos[obj_id] - d.cam_xpos[cam_id]
)

depth = -float(local[2])

half_v = np.deg2rad(m.cam_fovy[cam_id] / 2)
half_h = np.arctan(np.tan(half_v) * 640 / 480)

in_fov = bool(
    depth > 0
    and abs(np.arctan2(local[0], depth)) <= half_h
    and abs(np.arctan2(local[1], depth)) <= half_v
)

# 记录初始视觉。
renderer = mujoco.Renderer(
    m, height=480, width=640
)

for camera in ("front", "wrist"):
    renderer.update_scene(d, camera=f"{camera}_cam")
    Image.fromarray(
        renderer.render().copy()
    ).save(OUT / f"v7_ep27_{camera}.png")

renderer.close()

# 仅仿真稳定性检查。
max_collision_mm = max(
    initial_collision,
    default=0.0
)

for _ in range(100):
    mujoco.mj_step(m, d)

    max_collision_mm = max(
        max_collision_mm,
        *robot_object_penetrations(),
        0.0
    )

final_obj = d.xpos[obj_id].copy()

xy_drift_mm = float(
    np.linalg.norm(
        final_obj[:2] - initial_obj[:2]
    ) * 1000
)

z_drift_mm = float(
    abs(final_obj[2] - initial_obj[2]) * 1000
)

ready = bool(
    in_fov
    and max_collision_mm <= 0.5
    and xy_drift_mm < 5.0
    and z_drift_mm < 5.0
)

print("\n===== FINAL REPORT =====")

print("V7_SCENE_COMPILED: PASS")
print(
    "V6_OBJECT_XYZ:",
    np.round(old_position, 6).tolist()
)
print(
    "V7_OBJECT_XYZ:",
    np.round(initial_obj, 6).tolist()
)
print("Y_SHIFT_CM:", round(SHIFT[1] * 100, 4))
print("TARGET_CENTER_IN_WRIST_FOV:", in_fov)
print("INITIAL_ROBOT_OBJECT_COLLISIONS:", len(initial_collision))
print("MAX_ROBOT_OBJECT_PENETRATION_MM:", round(max_collision_mm, 4))
print("OBJECT_XY_DRIFT_MM:", round(xy_drift_mm, 4))
print("OBJECT_Z_DRIFT_MM:", round(z_drift_mm, 4))
print("V7_READY_FOR_DEMO_REPLAY:", ready)

result = {
    "stage": "B386.8.83",
    "v6_object_xyz": old_position.tolist(),
    "v7_object_xyz": initial_obj.tolist(),
    "shift_m": SHIFT.tolist(),
    "wrist_target_in_fov": in_fov,
    "initial_robot_object_collisions": len(initial_collision),
    "max_robot_object_penetration_mm": max_collision_mm,
    "object_xy_drift_mm": xy_drift_mm,
    "object_z_drift_mm": z_drift_mm,
    "ready_for_demo_replay": ready,
    "real_sim_calibrated": False,
    "active_scale": 0.0,
}

(OUT / "v7_validation.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("V6_XML_MODIFIED: NO")
print("ROBOT_XML_MODIFIED: NO")
print("REAL_SIM_CALIBRATED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("\nB386_8_83_COMPLETE")
