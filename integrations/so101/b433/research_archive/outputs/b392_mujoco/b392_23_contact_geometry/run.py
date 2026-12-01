import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_23_contact_geometry")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = Path(
    "outputs/b392_mujoco/"
    "b392_22_dynamic/"
    "B392_22_RESULTS.json"
)

previous = json.loads(PREVIOUS.read_text())
assert previous["summary"]["passed"]

source = json.loads(SOURCE.read_text())
record = source["records"][45]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

qids = []

for name in joint_names:
    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, name
    qids.append(int(m.jnt_qposadr[jid]))

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

d.qpos[:] = m.qpos0
d.qvel[:] = 0

q = np.asarray(
    previous["summary"]["final_q_deg"],
    dtype=float
)
d.qpos[qids] = np.deg2rad(q)

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

d.qpos[oq:oq+3] = xyz
d.qpos[oq+3:oq+7] = quat

mujoco.mj_forward(m, d)

center = d.geom_xpos[og].copy()
R = d.geom_xmat[og].reshape(3, 3)
half = m.geom_size[og].copy()

def name_of(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or f"geom_{gid}"
    )

def local_mm(world):
    return (
        R.T @ (np.asarray(world) - center) * 1000
    ).tolist()

jaw_geoms = []
fixed_tips = []
moving_tips = []

for gid in range(m.ngeom):
    name = name_of(gid)
    low = name.lower()

    if not any(
        word in low
        for word in ("jaw", "finger", "pad", "gripper")
    ):
        continue

    pos = d.geom_xpos[gid].copy()

    entry = {
        "id": gid,
        "name": name,
        "body": mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[gid])
        ),
        "type": int(m.geom_type[gid]),
        "size_mm": (m.geom_size[gid] * 1000).tolist(),
        "world_mm": (pos * 1000).tolist(),
        "object_local_mm": local_mm(pos),
        "contype": int(m.geom_contype[gid]),
        "conaffinity": int(m.geom_conaffinity[gid]),
    }

    jaw_geoms.append(entry)

    if name.startswith("fixed_jaw_sph_tip"):
        fixed_tips.append(pos)

    if name.startswith("moving_jaw_sph_tip"):
        moving_tips.append(pos)

assert len(fixed_tips) == 3
assert len(moving_tips) == 3

fixed = np.mean(fixed_tips, axis=0)
moving = np.mean(moving_tips, axis=0)

jaw_vector_local = R.T @ (moving - fixed)
jaw_vector_xy = jaw_vector_local[:2]

jaw_axis_angle_deg = float(
    np.degrees(
        np.arctan2(
            abs(jaw_vector_xy[1]),
            abs(jaw_vector_xy[0])
        )
    )
)

object_top = center[2] + half[2]

lowest_tip = min(
    p[2]
    for p in fixed_tips + moving_tips
)

tip_clearance_mm = float(
    (lowest_tip - object_top) * 1000
)

contacts = []

for c in d.contact[:d.ncon]:
    if c.dist >= 0:
        continue

    contacts.append({
        "geom1": name_of(int(c.geom1)),
        "geom2": name_of(int(c.geom2)),
        "penetration_mm": float(-c.dist * 1000),
    })

result = {
    "stage": "B392.23",
    "q_deg": q.tolist(),
    "object_center_world_m": center.tolist(),
    "object_half_size_mm": (half * 1000).tolist(),
    "fixed_tip_center_local_mm": local_mm(fixed),
    "moving_tip_center_local_mm": local_mm(moving),
    "jaw_vector_local_mm": (
        jaw_vector_local * 1000
    ).tolist(),
    "jaw_axis_angle_from_x_deg": jaw_axis_angle_deg,
    "tip_clearance_mm": tip_clearance_mm,
    "jaw_geoms": jaw_geoms,
    "penetrating_contacts": contacts,
    "descent_path_verified": False,
    "grasp_verified": False,
    "hardware_connected": False,
    "active_scale": 0.0,
}

path = OUT / "B392_23_RESULTS.json"
path.write_text(
    json.dumps(result, indent=2, ensure_ascii=False)
)

print("=" * 76)
print("B392.23 CONTACT GEOMETRY AUDIT")
print("=" * 76)

print("\n========== OBJECT ==========")
print("CENTER_WORLD_M:", center.tolist())
print("HALF_SIZE_MM:", (half * 1000).tolist())
print("TOP_Z_MM:", float(object_top * 1000))

print("\n========== JAW GEOMETRY ==========")
print(
    "FIXED_TIP_CENTER_LOCAL_MM:",
    local_mm(fixed)
)
print(
    "MOVING_TIP_CENTER_LOCAL_MM:",
    local_mm(moving)
)
print(
    "JAW_VECTOR_LOCAL_MM:",
    (jaw_vector_local * 1000).tolist()
)
print(
    "JAW_AXIS_ANGLE_FROM_X_DEG:",
    jaw_axis_angle_deg
)
print(
    "TIP_CLEARANCE_MM:",
    tip_clearance_mm
)

print("\n========== ALL JAW GEOMS ==========")
for entry in jaw_geoms:
    print(
        entry["name"],
        "LOCAL_MM=",
        np.round(
            entry["object_local_mm"], 3
        ).tolist(),
        "SIZE_MM=",
        np.round(
            entry["size_mm"], 3
        ).tolist(),
        "CONTYPE=",
        entry["contype"],
        "CONAFFINITY=",
        entry["conaffinity"],
    )

print("\n========== CONTACTS ==========")
print("PENETRATING_CONTACT_COUNT:", len(contacts))

for contact in contacts[:10]:
    print(contact)

print("\n========== SUMMARY ==========")
print("JAW_GEOM_COUNT:", len(jaw_geoms))
print("FIXED_TIP_COUNT:", len(fixed_tips))
print("MOVING_TIP_COUNT:", len(moving_tips))
print("DESCENT_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("RESULT_FILE:", path)
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.23 COMPLETE")
