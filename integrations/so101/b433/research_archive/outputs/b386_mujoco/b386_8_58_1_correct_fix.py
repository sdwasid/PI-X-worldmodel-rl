import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"
OUT = Path("outputs/b386_mujoco/b386_8_58")
OUT.mkdir(parents=True, exist_ok=True)

SOURCE_SCENE = BASE / "scene_b386_act70_visual_v1.xml"
SOURCE_ROBOT = BASE / "so101.xml"

TARGET_SCENE = BASE / "scene_b386_act70_visual_v2.xml"
TARGET_ROBOT = BASE / "so101_b386_act70_v2.xml"

assert SOURCE_SCENE.is_file()
assert SOURCE_ROBOT.is_file()

# 禁止覆盖任何现有文件
assert not TARGET_SCENE.exists(), "TARGET_SCENE_EXISTS"
assert not TARGET_ROBOT.exists(), "TARGET_ROBOT_EXISTS"

print("========== B386.8.58.1 CORRECT WRIST FIX ==========")

# 1. 载入 V1 场景，复现默认稳定状态
m = mujoco.MjModel.from_xml_path(str(SOURCE_SCENE))
d = mujoco.MjData(m)

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

for aid in range(m.nu):
    jid = int(m.actuator_trnid[aid, 0])
    assert jid >= 0

    qadr = int(m.jnt_qposadr[jid])
    low, high = m.actuator_ctrlrange[aid]

    d.ctrl[aid] = np.clip(d.qpos[qadr], low, high)

for _ in range(100):
    mujoco.mj_step(m, d)

cid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

bid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

assert cid >= 0 and bid >= 0

parent_id = int(m.cam_bodyid[cid])

parent_name = mujoco.mj_id2name(
    m, mujoco.mjtObj.mjOBJ_BODY, parent_id
)

assert parent_name == "camera_mount", parent_name

# 2. 计算默认姿态下指向目标的固定局部朝向
eye = d.cam_xpos[cid].copy()
target = d.xpos[bid].copy()

forward = target - eye
forward /= np.linalg.norm(forward)

z_axis = -forward

up = np.array([0., 0., 1.])
x_axis = np.cross(up, z_axis)
x_axis /= np.linalg.norm(x_axis)

y_axis = np.cross(z_axis, x_axis)
y_axis /= np.linalg.norm(y_axis)

world_R = np.column_stack((x_axis, y_axis, z_axis))
parent_R = d.xmat[parent_id].reshape(3, 3)

local_R = parent_R.T @ world_R

quat = np.empty(4)

mujoco.mju_mat2Quat(
    quat,
    np.ascontiguousarray(local_R.reshape(-1))
)

print("PARENT_BODY:", parent_name)
print("NEW_LOCAL_QUAT:", np.round(quat, 8).tolist())

# 3. 复制机器人 XML，在副本中修改 wrist_cam
robot_tree = ET.parse(SOURCE_ROBOT)
robot_root = robot_tree.getroot()

camera = robot_root.find(
    ".//camera[@name='wrist_cam']"
)

assert camera is not None, "WRIST_CAMERA_NOT_IN_SO101_XML"

for key in ("euler", "xyaxes", "zaxis", "axisangle"):
    camera.attrib.pop(key, None)

camera.set(
    "quat",
    " ".join(f"{v:.12g}" for v in quat)
)

assert camera.get("mode", "fixed") == "fixed"

# 4. 复制 V1 场景，替换 include 引用
scene_tree = ET.parse(SOURCE_SCENE)
scene_root = scene_tree.getroot()

includes = [
    element for element in scene_root.iter("include")
    if Path(element.get("file", "")).name == "so101.xml"
]

assert len(includes) == 1, (
    "EXPECTED_ONE_SO101_INCLUDE",
    [x.get("file") for x in scene_root.iter("include")]
)

includes[0].set("file", TARGET_ROBOT.name)

# 先创建两个新文件，旧文件保持不变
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

# 5. 编译并检查
new_m = mujoco.MjModel.from_xml_path(str(TARGET_SCENE))
new_d = mujoco.MjData(new_m)

assert new_m.nu == m.nu == 6
assert new_m.nq == m.nq
assert new_m.nv == m.nv

new_cid = mujoco.mj_name2id(
    new_m,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

assert new_cid >= 0

new_parent = int(new_m.cam_bodyid[new_cid])

new_parent_name = mujoco.mj_id2name(
    new_m,
    mujoco.mjtObj.mjOBJ_BODY,
    new_parent
)

assert new_parent_name == "camera_mount"

new_d.qpos[:] = d.qpos
new_d.qvel[:] = d.qvel
new_d.ctrl[:] = d.ctrl

mujoco.mj_forward(new_m, new_d)

R = new_d.cam_xmat[new_cid].reshape(3, 3)
actual_forward = -R[:, 2]

new_bid = mujoco.mj_name2id(
    new_m,
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

direction = (
    new_d.xpos[new_bid] - new_d.cam_xpos[new_cid]
)

direction /= np.linalg.norm(direction)

angle = float(np.degrees(np.arccos(
    np.clip(np.dot(actual_forward, direction), -1, 1)
)))

assert angle < 1.0, f"CAMERA_ALIGNMENT_FAILED: {angle}"

# 6. 生成对比图片
def render(model, data, camera_name):
    renderer = mujoco.Renderer(
        model, height=480, width=640
    )
    try:
        renderer.update_scene(data, camera=camera_name)
        return Image.fromarray(renderer.render().copy())
    finally:
        renderer.close()

before = render(m, d, "wrist_cam")
after = render(new_m, new_d, "wrist_cam")
front = render(new_m, new_d, "front_cam")

before.save(OUT / "wrist_before.png")
after.save(OUT / "wrist_after.png")

sheet = Image.new("RGB", (1280, 1020), "white")
draw = ImageDraw.Draw(sheet)

panels = [
    ("Wrist Before", before),
    ("Wrist After / Arm Mounted", after),
    ("Front / ACT70 V2", front),
]

for i, (title, img) in enumerate(panels):
    x = (i % 2) * 640
    y = (i // 2) * 510

    draw.text((x + 10, y + 8), title, fill="black")
    sheet.paste(img, (x, y + 30))

comparison = OUT / "wrist_fix_comparison.png"
sheet.save(comparison)

print("\n===== FINAL REPORT =====")
print("SCENE_COMPILED: PASS")
print("WRIST_PARENT_BODY:", new_parent_name)
print("TARGET_ANGLE_DEG:", round(angle, 5))
print("CAMERA_FIXED_TO_ARM: YES")
print("CAMERA_DYNAMIC_TRACKING: NO")
print("NEW_SCENE:", TARGET_SCENE)
print("NEW_ROBOT_XML:", TARGET_ROBOT)
print("COMPARISON_IMAGE:", comparison)
print("ORIGINAL_SO101_XML_MODIFIED: NO")
print("ORIGINAL_IK_SCENE_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_58_1_COMPLETE")
