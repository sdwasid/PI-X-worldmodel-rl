import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
)

SCENE = BASE / "scene_b386_act70_visual_v5.xml"

OUT = Path("outputs/b386_mujoco/b386_8_63")
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file(), "V5_SCENE_NOT_FOUND"

print("========== B386.8.63 V5 VALIDATION ==========")

m = mujoco.MjModel.from_xml_path(str(SENE)) if False else None
m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

jid = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE

wrist_id = get_id(
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

parent_id = int(m.cam_bodyid[wrist_id])

parent_name = mujoco.mj_id2name(
    m,
    mujoco.mjtObj.mjOBJ_BODY,
    parent_id
)

assert parent_name == "camera_mount"

def contacts():
    result = []

    for i in range(d.ncon):
        c = d.contact[i]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        if gid not in (g1, g2):
            continue

        other = g2 if g1 == gid else g1

        name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            other
        ) or f"geom_{other}"

        result.append({
            "geom": name,
            "distance_mm": round(
                float(c.dist) * 1000, 4
            )
        })

    return result

def capture(camera, filename):
    renderer = mujoco.Renderer(
        m,
        height=480,
        width=640
    )

    try:
        renderer.update_scene(
            d, camera=camera
        )

        img = Image.fromarray(
            renderer.render().copy()
        )

        img.save(OUT / filename)

        return img

    finally:
        renderer.close()

# 复现 ACT 环境的默认稳定过程。
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

for aid in range(m.nu):

    joint_id = int(m.actuator_trnid[aid, 0])
    assert joint_id >= 0

    qadr = int(m.jnt_qposadr[joint_id])

    lo, hi = m.actuator_ctrlrange[aid]

    d.ctrl[aid] = np.clip(
        d.qpos[qadr], lo, hi
    )

initial_xyz = d.geom_xpos[gid].copy()

for _ in range(100):
    mujoco.mj_step(m, d)

mujoco.mj_forward(m, d)

settled_xyz = d.geom_xpos[gid].copy()

xy_drift = float(
    np.linalg.norm(
        settled_xyz[:2] - initial_xyz[:2]
    )
)

z_change = float(
    settled_xyz[2] - initial_xyz[2]
)

contact_list = contacts()

non_table_penetration = max(
    [
        -c["distance_mm"]
        for c in contact_list
        if (
            c["geom"] != "b386_table"
            and c["distance_mm"] < 0
        )
    ],
    default=0.0
)

print("\n===== GEOMETRY =====")

print(
    "INITIAL_XYZ:",
    np.round(initial_xyz, 6).tolist()
)

print(
    "SETTLED_XYZ:",
    np.round(settled_xyz, 6).tolist()
)

print(
    "XY_DRIFT_MM:",
    round(xy_drift * 1000, 4)
)

print(
    "Z_CHANGE_MM:",
    round(z_change * 1000, 4)
)

print(
    "NON_TABLE_PENETRATION_MM:",
    round(non_table_penetration, 4)
)

print(
    "OBJECT_CONTACTS:",
    contact_list
)

# 仅检查当前稳定状态，不能代表完整抓取。
geometry_pass = (
    xy_drift < 0.005
    and abs(z_change) < 0.010
    and non_table_penetration < 0.5
    and np.isfinite(d.qpos).all()
)

print(
    "SETTLED_GEOMETRY_PASS:",
    geometry_pass
)

assert geometry_pass, "V5_GEOMETRY_VALIDATION_FAILED"

print("\n===== CAMERA RENDERING =====")

front = capture(
    "front_cam",
    "v5_front.png"
)

wrist = capture(
    "wrist_cam",
    "v5_wrist.png"
)

sheet = Image.new(
    "RGB", (1280, 510), "white"
)

draw = ImageDraw.Draw(sheet)

draw.text(
    (10, 8),
    "V5 / Front Camera",
    fill="black"
)

draw.text(
    (650, 8),
    "V5 / Wrist Camera",
    fill="black"
)

sheet.paste(front, (0, 30))
sheet.paste(wrist, (640, 30))

comparison = OUT / "v5_camera_comparison.png"
sheet.save(comparison)

print("COMPARISON_IMAGE:", comparison)

print("\n===== FINAL REPORT =====")

print("V5_SCENE_COMPILED: PASS")
print("SETTLED_GEOMETRY: PASS")
print("FRONT_RENDER: PASS")
print("WRIST_RENDER: PASS")
print("WRIST_PARENT_BODY:", parent_name)
print("BIN_COLLISION_VALIDATED: NO")
print("REAL_CAMERA_CALIBRATED: NO")
print("ACT_AUTONOMOUS_GRASP_VERIFIED: NO")

print("\n===== SAFETY =====")

print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("XML_MODIFIED: NO")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_63_COMPLETE")
