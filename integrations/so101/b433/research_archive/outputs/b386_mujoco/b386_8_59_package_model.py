import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"

SOURCE = BASE / "scene_b386_act70_visual_v2.xml"
TARGET = BASE / "scene_b386_act70_visual_v3.xml"

OUT = Path("outputs/b386_mujoco/b386_8_59")
OUT.mkdir(parents=True, exist_ok=True)

assert SOURCE.is_file(), "V2_SCENE_NOT_FOUND"
assert not TARGET.exists(), "V3_SCENE_ALREADY_EXISTS"

print("========== B386.8.59 PACKAGE MODEL ==========")

tree = ET.parse(SOURCE)
root = tree.getroot()

# 只修改独立场景中的抓取物体。
obj = root.find(".//body[@name='b386_object']")
assert obj is not None, "OBJECT_BODY_NOT_FOUND"

geom = obj.find(".//geom[@name='b386_object_geom']")
assert geom is not None, "OBJECT_GEOM_NOT_FOUND"

print("ORIGINAL_GEOM:", geom.attrib)

# 绿色长方体包装物的近似尺寸：
# 60 mm × 35 mm × 105 mm
#
# MuJoCo box 的 size 是半尺寸。
# 本阶段仅进行视觉近似，未进行真实尺寸标定。
geom.set("type", "box")
geom.set("size", "0.030 0.0175 0.0525")
geom.set("rgba", "0.15 0.72 0.20 1")

# 保留原始物体的 freejoint、质量等其他属性，
# 但本次不运行接触抓取实验。
tree.write(
    TARGET,
    encoding="utf-8",
    xml_declaration=True
)

old_m = mujoco.MjModel.from_xml_path(str(SOURCE))
new_m = mujoco.MjModel.from_xml_path(str(TARGET))

assert old_m.nu == new_m.nu == 6
assert old_m.nbody == new_m.nbody

print("\n===== MODEL CHECK =====")
print("V2_GEOMS:", old_m.ngeom)
print("V3_GEOMS:", new_m.ngeom)
print("ACTUATORS:", new_m.nu)

def render(model, camera):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    try:
        renderer.update_scene(data, camera=camera)
        return Image.fromarray(renderer.render().copy())
    finally:
        renderer.close()

panels = [
    ("V2 Front", render(old_m, "front_cam")),
    ("V2 Wrist", render(old_m, "wrist_cam")),
    ("V3 Front", render(new_m, "front_cam")),
    ("V3 Wrist", render(new_m, "wrist_cam")),
]

sheet = Image.new("RGB", (1280, 1020), "white")
draw = ImageDraw.Draw(sheet)

for i, (label, img) in enumerate(panels):
    x = (i % 2) * 640
    y = (i // 2) * 510

    draw.text((x + 10, y + 8), label, fill="black")
    sheet.paste(img, (x, y + 30))

comparison = OUT / "package_comparison.png"
sheet.save(comparison)

print("\n===== FINAL REPORT =====")
print("SCENE_COMPILED: PASS")
print("NEW_SCENE:", TARGET)
print("PACKAGE_SIZE_M:", [0.06, 0.035, 0.105])
print("COMPARISON_IMAGE:", comparison)
print("ORIGINAL_IK_SCENE_MODIFIED: NO")
print("V2_SCENE_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_59_COMPLETE")
