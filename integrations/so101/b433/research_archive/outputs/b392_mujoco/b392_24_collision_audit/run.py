import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_24_collision_audit")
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

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())

assert previous["summary"]["passed"]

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

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in joint_names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

q = np.asarray(
    previous["summary"]["final_q_deg"],
    dtype=float
)

xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

def initialize():
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        ) or f"geom_{gid}"
    )

jaw_ids = []

for gid in range(m.ngeom):
    name = geom_name(gid)

    if name.startswith(
        ("fixed_jaw_", "moving_jaw_")
    ):
        jaw_ids.append(gid)

def collect_contacts():

    contacts = []

    for c in d.contact[:d.ncon]:

        if c.dist >= 0:
            continue

        contacts.append({
            "geom1": geom_name(int(c.geom1)),
            "geom2": geom_name(int(c.geom2)),
            "penetration_mm": float(
                -c.dist * 1000
            ),
        })

    return contacts

initialize()

baseline_contacts = collect_contacts()

geometry = []

for gid in jaw_ids:

    name = geom_name(gid)

    geometry.append({
        "name": name,
        "geom_type": int(m.geom_type[gid]),
        "body_id": int(m.geom_bodyid[gid]),
        "contype": int(m.geom_contype[gid]),
        "conaffinity": int(m.geom_conaffinity[gid]),
        "size_mm": (
            m.geom_size[gid] * 1000
        ).tolist(),
        "world_position_m": (
            d.geom_xpos[gid]
        ).tolist(),
    })

disabled = [
    x for x in geometry
    if x["contype"] == 0
    and x["conaffinity"] == 0
]

print("=" * 76)
print("B392.24 COLLISION MODEL AUDIT")
print("=" * 76)

print("\n========== DISABLED JAW GEOMS ==========")

for item in disabled:
    print(
        item["name"],
        "TYPE=", item["geom_type"],
        "SIZE_MM=", item["size_mm"]
    )

print("\n========== BASELINE ==========")
print(
    "PENETRATING_CONTACTS:",
    len(baseline_contacts)
)

# Temporarily enable collision filtering for the
# disabled jaw geoms in memory only.
original_flags = {}

for gid in jaw_ids:

    if (
        int(m.geom_contype[gid]) == 0
        and int(m.geom_conaffinity[gid]) == 0
    ):

        original_flags[gid] = (
            int(m.geom_contype[gid]),
            int(m.geom_conaffinity[gid])
        )

        m.geom_contype[gid] = 1
        m.geom_conaffinity[gid] = 1

initialize()

enabled_contacts = collect_contacts()

print("\n========== TEMPORARY ENABLED ==========")
print(
    "PENETRATING_CONTACTS:",
    len(enabled_contacts)
)

for c in enabled_contacts[:20]:
    print(c)

# Restore the original collision flags.
for gid, (ct, ca) in original_flags.items():
    m.geom_contype[gid] = ct
    m.geom_conaffinity[gid] = ca

initialize()

result = {
    "stage": "B392.24",
    "scene": str(SCENE),
    "jaw_geom_count": len(geometry),
    "disabled_jaw_geoms": disabled,
    "all_jaw_geoms": geometry,
    "baseline_contacts": baseline_contacts,
    "temporary_enabled_contacts": enabled_contacts,
    "original_xml_modified": False,
    "collision_model_validated": False,
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "active_scale": 0.0,
}

output = OUT / "B392_24_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("JAW_GEOM_COUNT:", len(geometry))
print("DISABLED_JAW_GEOM_COUNT:", len(disabled))
print(
    "BASELINE_CONTACT_COUNT:",
    len(baseline_contacts)
)
print(
    "ENABLED_CONTACT_COUNT:",
    len(enabled_contacts)
)
print("ORIGINAL_XML_MODIFIED: False")
print("COLLISION_MODEL_VALIDATED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.24 COMPLETE")
