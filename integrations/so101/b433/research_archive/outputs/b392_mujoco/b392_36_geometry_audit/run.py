import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_36_geometry_audit"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P32 = ROOT / (
    "b392_mujoco/b392_32_translation_ik/"
    "B392_32_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p32 = json.loads(P32.read_text())

q = np.asarray(
    p32["summary"]["candidate_q_deg"],
    dtype=float
)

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
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(
    m.jnt_qposadr[
        int(m.body_jntadr[ob])
    ]
)

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)
quat /= np.linalg.norm(quat)

# Match B392.32's in-memory collision configuration.
for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def name_of(kind, idx):
    return (
        mujoco.mj_id2name(m, kind, idx)
        or f"UNNAMED_{idx}"
    )

def geom_info(gid):
    bid = int(m.geom_bodyid[gid])

    return {
        "id": gid,
        "name": name_of(
            mujoco.mjtObj.mjOBJ_GEOM, gid
        ),
        "body": name_of(
            mujoco.mjtObj.mjOBJ_BODY, bid
        ),
        "type": int(m.geom_type[gid]),
        "size": m.geom_size[gid].tolist(),
        "contype": int(m.geom_contype[gid]),
        "conaffinity": int(m.geom_conaffinity[gid])
    }

jaw_geoms = []

for gid in range(m.ngeom):
    info = geom_info(gid)
    text = (
        info["name"] + " " + info["body"]
    ).lower()

    if "jaw" in text or "gripper" in text:
        jaw_geoms.append(info)

print("=" * 72)
print("B392.36 GRIPPER GEOMETRY AUDIT")
print("=" * 72)

print("\n========== JAW GEOMETRIES ==========")

for info in jaw_geoms:
    print(
        f"ID={info['id']}",
        f"NAME={info['name']}",
        f"BODY={info['body']}",
        f"TYPE={info['type']}",
        f"CONTYPE={info['contype']}",
        f"CONAFFINITY={info['conaffinity']}"
    )

tip_ids = {}

for side in ("fixed", "moving"):
    ids = []

    for i in (1, 2, 3):
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        assert gid >= 0
        ids.append(gid)

    tip_ids[side] = ids

def forward(angle):
    qq = q.copy()
    qq[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def object_local(gid):
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    return (
        R.T @ (d.geom_xpos[gid] - center)
    ) * 1000

records = []

print("\n========== TIP MOTION ==========")

for angle in (45, 40, 35, 30, 25, 20, 15, 10, 5, 0):
    forward(angle)

    fixed = np.array([
        object_local(gid)
        for gid in tip_ids["fixed"]
    ])

    moving = np.array([
        object_local(gid)
        for gid in tip_ids["moving"]
    ])

    fixed_center = fixed.mean(axis=0)
    moving_center = moving.mean(axis=0)

    separation = moving_center - fixed_center

    distance = float(
        np.linalg.norm(separation)
    )

    entry = {
        "angle_deg": angle,
        "fixed_center_local_mm":
            fixed_center.tolist(),
        "moving_center_local_mm":
            moving_center.tolist(),
        "separation_local_mm":
            separation.tolist(),
        "separation_distance_mm":
            distance
    }

    records.append(entry)

    print(
        f"ANGLE={angle:02d}",
        "FIXED=",
        np.round(fixed_center, 2).tolist(),
        "MOVING=",
        np.round(moving_center, 2).tolist(),
        "SEPARATION=",
        np.round(separation, 2).tolist(),
        f"DIST={distance:.2f}mm"
    )

output = OUT / "B392_36_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.36",
            "jaw_geometries": jaw_geoms,
            "tip_motion": records,
            "geometry_audit_only": True,
            "grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        ensure_ascii=False,
        indent=2
    )
)

print("\n========== SUMMARY ==========")
print("JAW_GEOMETRY_COUNT:", len(jaw_geoms))
print(
    "DISABLED_JAW_GEOMETRIES:",
    [
        g["name"]
        for g in jaw_geoms
        if g["contype"] == 0
        or g["conaffinity"] == 0
    ]
)
print(
    "SEPARATION_AT_45_MM:",
    records[0]["separation_distance_mm"]
)
print(
    "SEPARATION_AT_0_MM:",
    records[-1]["separation_distance_mm"]
)
print("GEOMETRY_AUDIT_ONLY: True")
print("GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.36 COMPLETE")
