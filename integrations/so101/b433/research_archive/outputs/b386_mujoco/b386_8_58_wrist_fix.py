import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

MODEL_DIR = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
)

SOURCE = MODEL_DIR / "scene_b386_act70_visual_v1.xml"
TARGET = MODEL_DIR / "scene_b386_act70_visual_v2.xml"

OUT = Path("outputs/b386_mujoco/b386_8_58")
OUT.mkdir(parents=True, exist_ok=True)

assert SOURCE.is_file()
assert not TARGET.exists(), (
    "V2_SCENE_ALREADY_EXISTS: "
    "STOP_TO_AVOID_OVERWRITE"
)

print("========== B386.8.58 WRIST CAMERA FIX ==========")

m = mujoco.MjModel.from_xml_path(str(SOURCE))
d = mujoco.MjData(m)

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

cid = get_id(
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

bid = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

# 复现 ACT 环境的默认初始化。
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

for aid in range(m.nu):
    jid = int(m.actuator_trnid[aid, 0])
    qadr = int(m.jnt_qposadr[jid])

    low, high = m.actuator_ctrlrange[aid]

    d.ctrl[aid] = np.clip(
        d.qpos[qadr], low, high
    )

for _ in range(100):
    mujoco.mj_step(m, d)

# 计算目标在默认起始姿态下的观察方向。
eye = d.cam_xpos[cid].copy()
target = d.xpos[bid].copy()

forward = target - eye
forward /= np.linalg.norm(forward)

z_axis = -forward

world_up = np.array([0.0, 0.0, 1.0])

x_axis = np.cross(world_up, z_axis)

assert np.linalg.norm(x_axis) > 1e-8

x_axis /= np.linalg.norm(x_axis)

y_axis = np.cross(z_axis, x_axis)
y_axis /= np.linalg.norm(y_axis)

world_R = np.column_stack([
    x_axis, y_axis, z_axis
])

parent_id = int(m.cam_bodyid[cid])
parent_R = d.xmat[parent_id].reshape(3, 3)

local_R = parent_R.T @ world_R

quat = np.zeros(4)

mujoco.mju_mat2Quat(
    quat,
    np.ascontiguousarray(local_R.reshape(-1))
)

print("CAMERA_WORLD_XYZ:", eye.tolist())
print("TARGET_WORLD_XYZ:", target.tolist())
print("NEW_LOCAL_QUAT:", quat.tolist())

# 仅修改独立 XML 副本。
tree = ET.parse(SOURCE)
root = tree.getroot()

camera = root.find(
    ".//camera[@name='wrist_cam']"
)

if camera is None:
    worldbody = root.find("worldbody")
    assert worldbody is not None

    # 如果相机定义在被 include 的机器人模型中，
    # 在独立场景中通过新增固定相机名替代。
    camera = ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "b386_wrist_fixed_cam",
            "pos": "0.3383 0.05476 0.23676",
        }
    )

assert camera is not None

for key in (
    "xyaxes",
    "zaxis",
    "euler",
    "axisangle",
):
    camera.attrib.pop(key, None)

camera.set(
    "quat",
    " ".join(f"{x:.12g}" for x in quat)
)

tree.write(
    TARGET,
    encoding="utf-8",
    xml_declaration=True
)

new_model = mujoco.MjModel.from_xml_path(
    str(TARGET)
)

assert new_model.nu == m.nu == 6

new_data = mujoco.MjData(new_model)

# 两个模型使用完全相同的物理状态。
new_data.qpos[:] = d.qpos
new_data.qvel[:] = d.qvel
new_data.ctrl[:] = d.ctrl

mujoco.mj_forward(new_model, new_data)

def capture(model, data, camera_name):
    renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    try:
        renderer.update_scene(
            data,
            camera=camera_name
        )

        return Image.fromarray(
            renderer.render().copy()
        )
    finally:
        renderer.close()

before = capture(m, d, "wrist_cam")
after = capture(new_model, new_data, "wrist_cam")
front = capture(new_model, new_data, "front_cam")

before.save(OUT / "wrist_before.png")
after.save(OUT / "wrist_after.png")

sheet = Image.new(
    "RGB",
    (1280, 1020),
    "white"
)

draw = ImageDraw.Draw(sheet)

panels = [
    ("Wrist Before", before),
    ("Wrist After - Fixed Mount", after),
    ("Front - V2 Scene", front),
]

for i, (label, img) in enumerate(panels):
    x = (i % 2) * 640
    y = (i // 2) * 510

    draw.text(
        (x + 10, y + 8),
        label,
        fill="black"
    )

    sheet.paste(img, (x, y + 30))

comparison = OUT / "wrist_fix_comparison.png"
sheet.save(comparison)

# 验证相机朝向。
new_cid = mujoco.mj_name2id(
    new_model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

new_bid = mujoco.mj_name2id(
    new_model,
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

R = new_data.cam_xmat[new_cid].reshape(3, 3)

actual_forward = -R[:, 2]

direction = (
    new_data.xpos[new_bid]
    - new_data.cam_xpos[new_cid]
)

direction /= np.linalg.norm(direction)

angle = np.degrees(
    np.arccos(
        np.clip(
            np.dot(actual_forward, direction),
            -1.0,
            1.0
        )
    )
)

print("\n===== FINAL REPORT =====")

print("NEW_SCENE:", TARGET)
print("SCENE_COMPILED: PASS")
print("TARGET_ANGLE_DEG:", round(float(angle), 4))
print("WRIST_PARENT_BODY:",
      mujoco.mj_id2name(
          new_model,
          mujoco.mjtObj.mjOBJ_BODY,
          new_model.cam_bodyid[new_cid]
      ))
print("COMPARISON_IMAGE:", comparison)
print("CAMERA_FIXED_TO_ARM: YES")
print("CAMERA_DYNAMIC_TRACKING: NO")
print("REAL_CAMERA_CALIBRATED: NO")
print("ORIGINAL_SCENE_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

assert angle < 1.0

print("\nB386_8_58_COMPLETE")
