import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

OUT = Path("outputs/b386_mujoco/b386_8_52")
OUT.mkdir(parents=True, exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

cid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

bid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

assert cid >= 0 and bid >= 0

# 复现默认场景中的静止状态。
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

for i in range(m.nu):
    lo, hi = m.actuator_ctrlrange[i]
    d.ctrl[i] = np.clip(
        d.qpos[m.jnt_qposadr[
            m.actuator_trnid[i, 0]
        ]],
        lo,
        hi,
    )

for _ in range(100):
    mujoco.mj_step(m, d)

renderer = mujoco.Renderer(
    m, height=480, width=640
)

def capture(camera, filename):
    renderer.update_scene(d, camera=camera)
    img = Image.fromarray(
        renderer.render().copy()
    )
    img.save(OUT / filename)
    print("SAVED:", OUT / filename)
    return img

def angle_to_object():
    R = d.cam_xmat[cid].reshape(3, 3)

    forward = -R[:, 2]
    direction = d.xpos[bid] - d.cam_xpos[cid]
    direction /= np.linalg.norm(direction)

    cosine = np.clip(
        np.dot(forward, direction),
        -1.0,
        1.0,
    )

    return float(np.degrees(np.arccos(cosine)))

print("========== B386.8.52 CAMERA FIX ==========")

front = capture(
    "front_cam", "front_reference.png"
)

before = capture(
    "wrist_cam", "wrist_before.png"
)

print(
    "BEFORE_TARGET_ANGLE_DEG:",
    round(angle_to_object(), 3)
)

# 记录原始相机朝向。
original_quat = m.cam_quat[cid].copy()

# 相机世界位置和方块中心。
eye = d.cam_xpos[cid].copy()
target = d.xpos[bid].copy()

forward = target - eye
forward /= np.linalg.norm(forward)

# MuJoCo 相机沿局部 -Z 观察。
z_axis = -forward

world_up = np.array([0.0, 0.0, 1.0])

x_axis = np.cross(world_up, z_axis)

if np.linalg.norm(x_axis) < 1e-8:
    world_up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(world_up, z_axis)

x_axis /= np.linalg.norm(x_axis)

y_axis = np.cross(z_axis, x_axis)
y_axis /= np.linalg.norm(y_axis)

# 目标相机旋转矩阵：局部坐标到世界坐标。
world_R = np.column_stack([
    x_axis, y_axis, z_axis
])

# 转换到 camera_mount 的局部坐标系。
parent_id = int(m.cam_bodyid[cid])

parent_R = d.xmat[parent_id].reshape(3, 3)

local_R = parent_R.T @ world_R

quat = np.zeros(4)

mujoco.mju_mat2Quat(
    quat,
    np.ascontiguousarray(
        local_R.reshape(-1)
    ),
)

m.cam_quat[cid] = quat

mujoco.mj_forward(m, d)

after = capture(
    "wrist_cam", "wrist_after.png"
)

after_angle = angle_to_object()

print(
    "AFTER_TARGET_ANGLE_DEG:",
    round(after_angle, 3)
)

assert after_angle < 1.0, (
    f"CAMERA_AIM_FAILED: {after_angle}"
)

print(
    "CORRECTED_LOCAL_QUAT_WXYZ:",
    np.round(quat, 7).tolist()
)

# 生成并排对比图。
sheet = Image.new(
    "RGB", (1280, 1020), "white"
)

draw = ImageDraw.Draw(sheet)

panels = [
    ("Front Reference", front),
    ("Wrist Before", before),
    ("Wrist After", after),
]

for idx, (title, img) in enumerate(panels):
    x = (idx % 2) * 640
    y = (idx // 2) * 510

    draw.text(
        (x + 10, y + 8),
        title,
        fill="black",
    )

    sheet.paste(img, (x, y + 30))

comparison = OUT / "camera_before_after.png"

sheet.save(comparison)

# 恢复内存模型中的原始相机朝向。
m.cam_quat[cid] = original_quat
mujoco.mj_forward(m, d)

renderer.close()

print("\n===== FINAL REPORT =====")
print("CAMERA_TARGET_ALIGNMENT: PASS")
print("COMPARISON_IMAGE:", comparison)
print("ORIGINAL_XML_MODIFIED: NO")
print("ACT_MODEL_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_52_COMPLETE")
