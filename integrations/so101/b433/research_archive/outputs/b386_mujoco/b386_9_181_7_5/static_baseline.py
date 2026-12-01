import json
import mujoco
import numpy as np
from pathlib import Path

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

OUT = Path(
    "outputs/b386_mujoco/b386_9_181_7_5/"
    "certified_scene_baseline.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

import hashlib

digest = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert digest == EXPECTED_HASH

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# 仅计算初始运动学状态，不推进物理仿真
mujoco.mj_forward(model, data)

def geom(name):
    gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    if gid < 0:
        return None

    return {
        "id": int(gid),
        "size_m": model.geom_size[gid].tolist(),
        "world_xyz": data.geom_xpos[gid].tolist(),
        "half_height_m": float(model.geom_size[gid][2]),
    }

def site(name):
    sid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, name
    )
    if sid < 0:
        return None
    return data.site_xpos[sid].tolist()

names = [
    "b386_table",
    "b386_object_geom",
    "b386_visual_bin1_floor",
    "b386_visual_bin2_floor",
]

geometries = {
    name: geom(name)
    for name in names
}

object_geom = geometries["b386_object_geom"]
table = geometries["b386_table"]

print("========== CERTIFIED SCENE ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH:", digest)

print("\n========== INITIAL GEOMETRY ==========")

for name, value in geometries.items():
    print(name, value)

print("\n========== TASK POSITIONS ==========")
print("OBJECT:", data.xpos[
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
    )
].tolist())

print("GRIPPER:", site("gripperframe"))
print("TARGET:", site("b386_target"))

print("\n========== TABLE HEIGHT ==========")
table_top = (
    table["world_xyz"][2] + table["half_height_m"]
)
print("TABLE_TOP_M:", table_top)

print("\n========== OBJECT BOUNDS ==========")
object_bottom = (
    object_geom["world_xyz"][2]
    - object_geom["half_height_m"]
)
object_top = (
    object_geom["world_xyz"][2]
    + object_geom["half_height_m"]
)

print("OBJECT_BOTTOM_M:", object_bottom)
print("OBJECT_TOP_M:", object_top)
print("OBJECT_CENTER_M:", object_geom["world_xyz"][2])

print("\n========== INITIAL CONTACTS ==========")
print("CONTACT_COUNT_AFTER_FORWARD:", data.ncon)

report = {
    "mujoco_version": mujoco.__version__,
    "scene_sha256": digest,
    "geometries": geometries,
    "gripper_xyz": site("gripperframe"),
    "target_xyz": site("b386_target"),
    "table_top_m": table_top,
    "object_bottom_m": object_bottom,
    "object_top_m": object_top,
    "initial_contacts": int(data.ncon),
    "mj_step_executed": False,
    "xml_modified": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", OUT)
print("B386_9_181_7_5_COMPLETE")
