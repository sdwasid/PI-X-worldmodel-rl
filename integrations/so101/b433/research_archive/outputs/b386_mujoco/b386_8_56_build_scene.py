import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

MODEL_DIR = (
    Path.home()
    / "mujoco_menagerie"
    / "robotstudio_so101"
)

SOURCE = MODEL_DIR / "scene_b386_pick_place.xml"
TARGET = MODEL_DIR / "scene_b386_act70_visual_v1.xml"

OUT = Path("outputs/b386_mujoco/b386_8_56")
OUT.mkdir(parents=True, exist_ok=True)

assert SOURCE.is_file()

print("========== B386.8.56 BUILD ACT70 SCENE ==========")

# --------------------------------------------------
# 1. 原始场景
# --------------------------------------------------

original_model = mujoco.MjModel.from_xml_path(
    str(SOURCE)
)

original_data = mujoco.MjData(original_model)
mujoco.mj_forward(original_model, original_data)

obj_id = mujoco.mj_name2id(
    original_model,
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

assert obj_id >= 0

object_xyz = original_data.xpos[obj_id].copy()

print("ORIGINAL_OBJECT_XYZ:", object_xyz.tolist())

# --------------------------------------------------
# 2. 修改 XML 副本
# --------------------------------------------------

if not TARGET.exists():

    tree = ET.parse(SOURCE)
    root = tree.getroot()

    world = root.find("worldbody")
    assert world is not None, "WORLDBODY_NOT_FOUND"

    front = root.find(
        ".//camera[@name='front_cam']"
    )

    assert front is not None, "FRONT_CAMERA_NOT_FOUND"

    # Front Camera 改成近似俯视两个容器。
    eye = np.array([0.49, -0.24, 0.78])

    target = np.array([
        float(object_xyz[0]),
        float(object_xyz[1] + 0.085),
        0.12,
    ])

    forward = target - eye
    forward /= np.linalg.norm(forward)

    z_axis = -forward

    up = np.array([0.0, 0.0, 1.0])

    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    rotation = np.column_stack([
        x_axis, y_axis, z_axis
    ])

    quat = np.zeros(4)

    mujoco.mju_mat2Quat(
        quat,
        np.ascontiguousarray(
            rotation.reshape(-1)
        ),
    )

    front.set(
        "pos",
        " ".join(map(str, eye))
    )

    # MuJoCo 摄像头只允许一种朝向定义。
    for key in ("xyaxes", "zaxis", "euler", "axisangle"):
        front.attrib.pop(key, None)

    front.set(
        "quat",
        " ".join(map(str, quat))
    )

    front.set("fovy", "60")

    # --------------------------------------------------
    # 3. 新增两个视觉收纳盒
    # --------------------------------------------------

    # 仅为视觉近似，不参与物理碰撞。
    # 后续再依据真实尺寸进行物理建模。

    centers = [
        (
            float(object_xyz[0]),
            float(object_xyz[1])
        ),
        (
            float(object_xyz[0]),
            float(object_xyz[1] + 0.19)
        ),
    ]

    half_x = 0.095
    half_y = 0.080
    wall = 0.003
    height = 0.055

    floor_z = 0.103

    def add_box(name, pos, size, rgba):
        ET.SubElement(
            world,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": " ".join(map(str, pos)),
                "size": " ".join(map(str, size)),
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            }
        )

    for index, (cx, cy) in enumerate(
        centers, start=1
    ):

        prefix = f"b386_visual_bin{index}"

        add_box(
            prefix + "_floor",
            [cx, cy, floor_z],
            [half_x, half_y, 0.002],
            "0.85 0.93 1 0.16",
        )

        for sign, side in [
            (-1, "left"),
            (1, "right"),
        ]:
            add_box(
                prefix + "_" + side,
                [
                    cx + sign * half_x,
                    cy,
                    floor_z + height,
                ],
                [wall, half_y, height],
                "0.83 0.91 1 0.20",
            )

        for sign, side in [
            (-1, "near"),
            (1, "far"),
        ]:
            add_box(
                prefix + "_" + side,
                [
                    cx,
                    cy + sign * half_y,
                    floor_z + height,
                ],
                [half_x, wall, height],
                "0.83 0.91 1 0.20",
            )

    # 使用独立文件，绝不覆盖成功的 IK 场景。
    tree.write(
        TARGET,
        encoding="utf-8",
        xml_declaration=True
    )

    print("NEW_SCENE_CREATED:", TARGET)

else:
    print("NEW_SCENE_ALREADY_EXISTS:", TARGET)

# --------------------------------------------------
# 4. 编译场景
# --------------------------------------------------

new_model = mujoco.MjModel.from_xml_path(
    str(TARGET)
)

new_data = mujoco.MjData(new_model)

mujoco.mj_forward(new_model, new_data)

print("\n===== MODEL CHECK =====")

print("ORIGINAL_BODIES:", original_model.nbody)
print("NEW_BODIES:", new_model.nbody)

print("ORIGINAL_GEOMS:", original_model.ngeom)
print("NEW_GEOMS:", new_model.ngeom)

print("ORIGINAL_ACTUATORS:", original_model.nu)
print("NEW_ACTUATORS:", new_model.nu)

assert new_model.nu == original_model.nu == 6
assert new_model.nbody == original_model.nbody

# --------------------------------------------------
# 5. 图像对比
# --------------------------------------------------

def render(model, data, camera):
    renderer = mujoco.Renderer(
        model,
        height=480,
        width=640,
    )

    try:
        renderer.update_scene(
            data,
            camera=camera
        )

        rgb = renderer.render().copy()

    finally:
        renderer.close()

    return Image.fromarray(rgb)

panels = [
    (
        "Original / Front",
        render(
            original_model,
            original_data,
            "front_cam"
        )
    ),
    (
        "Original / Wrist",
        render(
            original_model,
            original_data,
            "wrist_cam"
        )
    ),
    (
        "ACT70 Approx Scene / Front",
        render(
            new_model,
            new_data,
            "front_cam"
        )
    ),
    (
        "ACT70 Approx Scene / Wrist",
        render(
            new_model,
            new_data,
            "wrist_cam"
        )
    ),
]

sheet = Image.new(
    "RGB",
    (1280, 1020),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, (label, image) in enumerate(panels):

    x = (i % 2) * 640
    y = (i // 2) * 510

    draw.text(
        (x + 10, y + 8),
        label,
        fill="black"
    )

    sheet.paste(
        image,
        (x, y + 30)
    )

comparison = OUT / "act70_scene_comparison.png"
sheet.save(comparison)

print("\n===== FINAL REPORT =====")

print("SCENE_COMPILED: PASS")
print("NEW_SCENE:", TARGET)
print("COMPARISON_IMAGE:", comparison)
print("ORIGINAL_SCENE_PRESERVED: YES")
print("BIN_COLLISION_ENABLED: NO")
print("ORIGINAL_OBJECT_PHYSICS_UNCHANGED: YES")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_56_COMPLETE")
