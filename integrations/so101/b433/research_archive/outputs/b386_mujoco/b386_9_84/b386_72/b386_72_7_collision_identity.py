import os
import json
import hashlib
from pathlib import Path
from collections import Counter

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84")

SCENE = ROOT / "scene_v15_shifted_wall" / (
    "scene_b386_act70_visual_v15_shifted_wall_b386_70.xml"
)

REPORT = ROOT / "b386_72/b386_72_5_dynamic_replay.json"

OUT = ROOT / "b386_72/b386_72_7_collision_identity.json"

m = mujoco.MjModel.from_xml_path(str(SCENE))
r = json.loads(REPORT.read_text())

records = r["records"]

TYPE = {
    0: "PLANE",
    1: "HFIELD",
    2: "SPHERE",
    3: "CAPSULE",
    4: "ELLIPSOID",
    5: "CYLINDER",
    6: "BOX",
    7: "MESH",
}

def gid(name):
    if name.startswith("geom_"):
        return int(name.split("_")[1])

    return int(mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    ))

def geom_info(name):
    i = gid(name)

    if i < 0 or i >= m.ngeom:
        return {"name": name, "ERROR": "INVALID_ID"}

    bid = int(m.geom_bodyid[i])

    body = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_BODY, bid
    ) or f"body_{bid}"

    return {
        "id": i,
        "name": mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ),
        "body": body,
        "type": TYPE.get(int(m.geom_type[i])),
        "group": int(m.geom_group[i]),
        "contype": int(m.geom_contype[i]),
        "conaffinity": int(m.geom_conaffinity[i]),
        "dataid": int(m.geom_dataid[i]),
        "size": m.geom_size[i].tolist(),
        "local_pos": m.geom_pos[i].tolist(),
        "friction": m.geom_friction[i].tolist(),
        "condim": int(m.geom_condim[i]),
        "body_mass": float(m.body_mass[bid]),
        "body_inertia": m.body_inertia[bid].tolist(),
    }

print("========== B386.72.7 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_SHA256:",
      hashlib.sha256(SCENE.read_bytes()).hexdigest())

print("\n========== 1. OBJECT GEOMETRY ==========")

object_info = geom_info("b386_object_geom")
print(json.dumps(object_info, indent=2))

if object_info["type"] == "BOX":
    print("BOX_HALF_HEIGHT_MM:",
          object_info["size"][2] * 1000)
else:
    print("PHYSICAL_HALF_HEIGHT: NOT_INFERRED_FROM_GEOM_SIZE")
    print("MESH_OR_OTHER_GEOMETRY_REQUIRES_SEPARATE_BOUNDS_AUDIT")

print("\n========== 2. COLLISION GEOMETRY IDENTITY ==========")

targets = [
    "geom_42",
    "geom_53",
    "fixed_jaw_box3",
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
    "moving_jaw_box1",
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
    "camera_box2",
    "b386_visual_bin1_far",
    "b386_visual_bin2_near",
    "floor",
    "b386_table",
]

infos = {}

for name in targets:
    try:
        info = geom_info(name)
        infos[name] = info
        print(json.dumps(info))
    except Exception as e:
        print(name, "ERROR:", str(e))

print("\n========== 3. OBJECT COLLISION MASKS ==========")

obj = gid("b386_object_geom")

for name, info in infos.items():
    other = info["id"]

    if other == obj:
        continue

    allowed = bool(
        (int(m.geom_contype[obj])
         & int(m.geom_conaffinity[other]))
        or
        (int(m.geom_contype[other])
         & int(m.geom_conaffinity[obj]))
    )

    print({
        "object": "b386_object_geom",
        "other": name,
        "mask_allows": allowed,
    })

print("\n========== 4. CONTACT FRAME AUDIT ==========")

check_frames = [
    102, 120, 145, 151, 181, 186,
    187, 211, 240, 244, 246, 247,
    248, 249, 260, 271, 359
]

for frame in check_frames:
    if frame > len(records):
        continue

    x = records[frame - 1]

    print({
        "frame": frame,
        "object_xyz": x["object_xyz"],
        "jaw_gap_mm": x["jaw_gap_mm"],
        "fixed_pad": x["fixed_pad_contact"],
        "moving_pad": x["moving_pad_contact"],
        "nonpad": x["nonpad_jaw_contact"],
        "support": x["support_contact"],
        "other": x["other_contact"],
        "contacts": [
            {
                "geom": c["geom"],
                "penetration_mm": c["penetration_mm"],
                "force_N": c["normal_force_N"],
            }
            for c in x["contacts"]
        ],
    })

print("\n========== 5. CLEAN GRASP ANALYSIS ==========")

both = []
clean = []

for i, x in enumerate(records):
    if x["fixed_pad_contact"] and x["moving_pad_contact"]:
        both.append(i + 1)

        if not (
            x["nonpad_jaw_contact"]
            or x["support_contact"]
            or x["other_contact"]
        ):
            clean.append(i + 1)

print("BOTH_PAD_FRAMES:", len(both))
print("CLEAN_BOTH_PAD_FRAMES:", len(clean))
print("BOTH_PAD_INTERVAL:", both)
print("CLEAN_GRASP_INTERVAL:", clean)

print("\n========== 6. FINAL SAFETY ==========")

print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

result = {
    "stage": "B386.72.7",
    "scene_sha256": hashlib.sha256(
        SCENE.read_bytes()
    ).hexdigest(),
    "object_geometry": object_info,
    "geometry": infos,
    "both_pad_frames": both,
    "clean_both_pad_frames": clean,
    "xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("REPORT:", OUT)
print("B386_72_7_COMPLETE")
