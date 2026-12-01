import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
)

SOURCE = BASE / "scene_b386_act70_visual_v3.xml"
TARGET = BASE / "scene_b386_act70_visual_v4.xml"

assert SOURCE.is_file(), "V3_SCENE_NOT_FOUND"
assert not TARGET.exists(), "V4_ALREADY_EXISTS"

print("========== B386.8.61 PACKAGE FIX ==========")

tree = ET.parse(SOURCE)
root = tree.getroot()

obj = root.find(".//body[@name='b386_object']")
assert obj is not None, "OBJECT_BODY_NOT_FOUND"

print("ORIGINAL_BODY:", obj.attrib)

# 真实包装物高度 105 mm（当前近似模型）。
# 依据已验证的桌面高度 0.100 m，
# 将包装物底部调整到桌面高度。
NEW_Z = 0.1525

# 只修改物体初始高度。
if "pos" in obj.attrib:
    old = np.fromstring(obj.get("pos"), sep=" ")
    assert old.size == 3
    old[2] = NEW_Z
    obj.set(
        "pos",
        " ".join(f"{x:.8f}" for x in old)
    )
else:
    raise RuntimeError(
        "OBJECT_BODY_POS_NOT_FOUND"
    )

tree.write(
    TARGET,
    encoding="utf-8",
    xml_declaration=True
)

print("NEW_SCENE:", TARGET)

m = mujoco.MjModel.from_xml_path(str(TARGET))
d = mujoco.MjData(m)

mujoco.mj_forward(m, d)

gid = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert gid >= 0

center = d.geom_xpos[gid].copy()
size = m.geom_size[gid].copy()

bottom = center[2] - size[2]

contacts = []

for i in range(d.ncon):
    c = d.contact[i]

    if gid not in (
        int(c.geom1),
        int(c.geom2)
    ):
        continue

    other = (
        int(c.geom2)
        if int(c.geom1) == gid
        else int(c.geom1)
    )

    other_name = mujoco.mj_id2name(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        other
    )

    contacts.append((
        other_name,
        float(c.dist)
    ))

print("\n===== INITIAL GEOMETRY =====")

print(
    "CENTER_XYZ:",
    np.round(center, 6).tolist()
)
print("BOTTOM_Z:", round(float(bottom), 6))
print("CONTACT_COUNT:", len(contacts))
print("CONTACTS:", contacts)

# 检查是否存在明显穿透。
max_penetration = max(
    [-dist for _, dist in contacts if dist < 0],
    default=0.0
)

print(
    "MAX_PENETRATION_MM:",
    round(max_penetration * 1000, 4)
)

assert max_penetration < 0.002, (
    "PACKAGE_STILL_PENETRATING"
)

print("\n===== PHYSICS STABILITY =====")

# 不控制机械臂，只运行离线 MuJoCo 稳定测试。
initial_z = float(center[2])

for _ in range(100):
    mujoco.mj_step(m, d)

final_center = d.geom_xpos[gid].copy()

print(
    "FINAL_CENTER_XYZ:",
    np.round(final_center, 6).tolist()
)

print(
    "CENTER_Z_CHANGE_MM:",
    round(
        (final_center[2]-initial_z)*1000,
        4
    )
)

assert np.isfinite(d.qpos).all()

print("\n===== FINAL REPORT =====")
print("V4_SCENE_COMPILED: PASS")
print("PACKAGE_PENETRATION_FIXED: PASS")
print("ORIGINAL_IK_SCENE_MODIFIED: NO")
print("V3_SCENE_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("SIMULATION_ONLY: YES")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_61_COMPLETE")
