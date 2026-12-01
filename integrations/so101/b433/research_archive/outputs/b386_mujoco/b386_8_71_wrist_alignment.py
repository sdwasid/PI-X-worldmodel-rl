import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"

SOURCE_SCENE = BASE / "scene_b386_act70_visual_v5.xml"
SOURCE_ROBOT = BASE / "so101_b386_act70_v2.xml"

TARGET_SCENE = BASE / "scene_b386_act70_visual_v6.xml"
TARGET_ROBOT = BASE / "so101_b386_act70_v3.xml"

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_8_71")

for path in (SOURCE_SCENE, SOURCE_ROBOT, DATA):
    assert path.is_file(), path

for path in (TARGET_SCENE, TARGET_ROBOT):
    assert not path.exists(), f"TARGET_ALREADY_EXISTS: {path}"

EPISODES = [27, 56, 3, 9, 36]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

table = pq.read_table(
    DATA,
    columns=["episode_index", "observation.state"]
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

states = {}

for ep in EPISODES:
    indices = np.flatnonzero(eps == ep)
    assert len(indices) > 0
    states[ep] = np.asarray(
        table["observation.state"][int(indices[0])].as_py(),
        dtype=float
    )[:6]

m = mujoco.MjModel.from_xml_path(str(SOURCE_SCENE))
d = mujoco.MjData(m)

def get_id(model, kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    assert result >= 0, name
    return int(result)

qids = []

for name in JOINTS:
    jid = get_id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    qids.append(int(m.jnt_qposadr[jid]))

grip_aid = get_id(
    m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
)

glo, ghi = m.actuator_ctrlrange[grip_aid]

cid = get_id(
    m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

bid = get_id(
    m, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

parent = int(m.cam_bodyid[cid])

assert mujoco.mj_id2name(
    m, mujoco.mjtObj.mjOBJ_BODY, parent
) == "camera_mount"

def set_pose(model, data, state):
    q = np.zeros(6)
    q[:5] = np.deg2rad(state[:5])

    q[5] = (
        glo
        + np.clip(state[5], 0, 100) / 100
        * (ghi - glo)
    )

    mujoco.mj_resetData(model, data)
    data.qpos[qids] = q
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

def target_angle(model, data, camera_id, body_id):
    R = data.cam_xmat[camera_id].reshape(3, 3)

    forward = -R[:, 2]

    direction = (
        data.xpos[body_id] - data.cam_xpos[camera_id]
    )

    distance = float(np.linalg.norm(direction))
    assert distance > 0

    direction /= distance

    angle = np.degrees(np.arccos(
        np.clip(np.dot(forward, direction), -1, 1)
    ))

    local = R.T @ (
        data.xpos[body_id] - data.cam_xpos[camera_id]
    )

    depth = -float(local[2])

    if depth <= 0:
        in_fov = False
    else:
        half_v = np.deg2rad(model.cam_fovy[camera_id] / 2)
        half_h = np.arctan(np.tan(half_v) * (640 / 480))

        in_fov = bool(
            abs(np.arctan2(local[0], depth)) <= half_h
            and abs(np.arctan2(local[1], depth)) <= half_v
        )

    return float(angle), distance, in_fov

print("========== B386.8.71 WRIST ALIGNMENT ==========")

# 1. 使用 Episode 27 的起始数值确定局部固定朝向。
set_pose(m, d, states[27])

eye = d.cam_xpos[cid].copy()
target = d.xpos[bid].copy()

forward = target - eye
forward /= np.linalg.norm(forward)

z_axis = -forward

up = np.array([0.0, 0.0, 1.0])

x_axis = np.cross(up, z_axis)
assert np.linalg.norm(x_axis) > 1e-8
x_axis /= np.linalg.norm(x_axis)

y_axis = np.cross(z_axis, x_axis)
y_axis /= np.linalg.norm(y_axis)

world_R = np.column_stack(
    (x_axis, y_axis, z_axis)
)

parent_R = d.xmat[parent].reshape(3, 3)
local_R = parent_R.T @ world_R

quat = np.zeros(4)

mujoco.mju_mat2Quat(
    quat,
    np.ascontiguousarray(local_R.reshape(-1))
)

print("REFERENCE_EPISODE: 27")
print("NEW_LOCAL_QUAT:", np.round(quat, 8).tolist())

# 2. 创建独立机器人副本。
robot_tree = ET.parse(SOURCE_ROBOT)
robot_root = robot_tree.getroot()

camera = robot_root.find(
    ".//camera[@name='wrist_cam']"
)
assert camera is not None

for attr in (
    "euler", "xyaxes", "zaxis", "axisangle"
):
    camera.attrib.pop(attr, None)

camera.set(
    "quat",
    " ".join(f"{x:.12g}" for x in quat)
)

# 3. 创建独立场景副本。
scene_tree = ET.parse(SOURCE_SCENE)
scene_root = scene_tree.getroot()

includes = [
    item for item in scene_root.iter("include")
    if Path(item.get("file", "")).name
    == SOURCE_ROBOT.name
]

assert len(includes) == 1, "ROBOT_INCLUDE_NOT_FOUND"

includes[0].set("file", TARGET_ROBOT.name)

robot_tree.write(
    TARGET_ROBOT,
    encoding="utf-8",
    xml_declaration=True
)

scene_tree.write(
    TARGET_SCENE,
    encoding="utf-8",
    xml_declaration=True
)

# 4. 重新编译并检查。
new_m = mujoco.MjModel.from_xml_path(str(TARGET_SCENE))
new_d = mujoco.MjData(new_m)

assert new_m.nu == m.nu == 6
assert new_m.nq == m.nq
assert new_m.nv == m.nv

new_cid = get_id(
    new_m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

new_bid = get_id(
    new_m, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

new_parent = int(new_m.cam_bodyid[new_cid])

assert mujoco.mj_id2name(
    new_m,
    mujoco.mjtObj.mjOBJ_BODY,
    new_parent
) == "camera_mount"

# 5. 一次性测试五组起始姿态。
renderer = mujoco.Renderer(
    new_m,
    height=480,
    width=640
)

sheet = Image.new(
    "RGB",
    (1280, len(EPISODES) * 510),
    "white"
)

draw = ImageDraw.Draw(sheet)

results = []

for row, ep in enumerate(EPISODES):

    set_pose(new_m, new_d, states[ep])

    angle, distance, in_fov = target_angle(
        new_m, new_d, new_cid, new_bid
    )

    results.append({
        "episode": ep,
        "angle_deg": angle,
        "distance_cm": distance * 100,
        "target_center_in_fov": in_fov,
    })

    for col, name in enumerate(("front", "wrist")):

        renderer.update_scene(
            new_d,
            camera=f"{name}_cam"
        )

        img = Image.fromarray(
            renderer.render().copy()
        )

        x = col * 640
        y = row * 510

        draw.text(
            (x + 10, y + 8),
            f"Episode {ep} / {name}",
            fill="black"
        )

        sheet.paste(img, (x, y + 30))

    print(
        "EPISODE:", ep,
        "TARGET_ANGLE_DEG:", round(angle, 3),
        "DISTANCE_CM:", round(distance * 100, 3),
        "TARGET_CENTER_IN_FOV:", in_fov
    )

renderer.close()

comparison = OUT / "wrist_alignment_5episodes.png"
sheet.save(comparison)

# 6. 结果保存。
report = OUT / "wrist_alignment_report.json"

report.write_text(
    json.dumps({
        "stage": "B386.8.71",
        "scene": str(TARGET_SCENE),
        "robot": str(TARGET_ROBOT),
        "reference_episode": 27,
        "local_quat": quat.tolist(),
        "results": results,
        "real_camera_calibrated": False,
        "physical_joint_mapping_calibrated": False,
        "active_scale": 0.0,
    }, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL REPORT =====")
print("V6_SCENE_COMPILED: PASS")
print("WRIST_PARENT_BODY: camera_mount")
print("REFERENCE_EPISODE: 27")
print(
    "TARGET_CENTER_IN_FOV_COUNT:",
    sum(x["target_center_in_fov"] for x in results)
)
print("EPISODES_CHECKED:", len(results))
print("COMPARISON_IMAGE:", comparison)
print("REPORT:", report)
print("REAL_CAMERA_CALIBRATED: NO")
print("PHYSICAL_JOINT_MAPPING_CALIBRATED: NO")
print("V5_SCENE_MODIFIED: NO")
print("ORIGINAL_IK_SCENE_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_71_COMPLETE")
