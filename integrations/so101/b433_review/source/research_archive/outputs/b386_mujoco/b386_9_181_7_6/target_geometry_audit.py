import json
import hashlib
import mujoco
import numpy as np

from pathlib import Path

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

OUT = Path(
    "outputs/b386_mujoco/b386_9_181_7_6/"
    "target_geometry_audit.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert mujoco.__version__ == "3.12.0"

digest = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert digest == EXPECTED_HASH

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

def get_id(kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise RuntimeError("MISSING: " + name)
    return int(result)

def box_info(name):
    gid = get_id(mujoco.mjtObj.mjOBJ_GEOM, name)

    center = data.geom_xpos[gid].copy()
    size = model.geom_size[gid].copy()
    rotation = data.geom_xmat[gid].reshape(3, 3)

    half_z = float(
        np.dot(np.abs(rotation[2, :]), size)
    )

    return {
        "id": gid,
        "center": center.tolist(),
        "half_height": half_z,
        "bottom": float(center[2] - half_z),
        "top": float(center[2] + half_z),
        "size": size.tolist(),
    }

object_info = box_info("b386_object_geom")
floor_info = box_info("b386_visual_bin2_floor")

target_id = get_id(
    mujoco.mjtObj.mjOBJ_SITE,
    "b386_target"
)

target = data.site_xpos[target_id].copy()

object_supported_center = (
    floor_info["top"] + object_info["half_height"]
)

print("========== TARGET GEOMETRY ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH:", digest)

print("\nOBJECT:")
print(json.dumps(object_info, indent=2))

print("\nBIN2 FLOOR:")
print(json.dumps(floor_info, indent=2))

print("\nTARGET XYZ:", target.tolist())

print("\n========== SUPPORT CALCULATION ==========")
print(
    "OBJECT_CENTER_WHEN_SUPPORTED:",
    object_supported_center
)

print(
    "TARGET_Z:",
    float(target[2])
)

print(
    "TARGET_VERTICAL_OFFSET_MM:",
    (target[2] - object_supported_center) * 1000
)

print(
    "TARGET_XY_DISTANCE_MM:",
    np.linalg.norm(
        object_info["center"][:2] - target[:2]
    ) * 1000
)

print("\n========== BIN2 WALLS ==========")

walls = {}

for name in (
    "b386_visual_bin2_left",
    "b386_visual_bin2_right",
    "b386_visual_bin2_near",
    "b386_visual_bin2_far",
):
    walls[name] = box_info(name)
    print(name, walls[name])

report = {
    "mujoco_version": mujoco.__version__,
    "scene_sha256": digest,
    "object": object_info,
    "bin2_floor": floor_info,
    "target_xyz": target.tolist(),
    "supported_object_center_z": object_supported_center,
    "target_vertical_offset_mm": float(
        (target[2] - object_supported_center) * 1000
    ),
    "bin2_walls": walls,
    "mj_step_executed": False,
    "xml_modified": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", OUT)
print("B386_9_181_7_6_COMPLETE")
