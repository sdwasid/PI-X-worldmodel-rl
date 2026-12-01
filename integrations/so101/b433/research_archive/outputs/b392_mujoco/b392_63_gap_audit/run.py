import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_63_gap_audit"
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

P62 = ROOT / (
    "b392_mujoco/"
    "b392_62_opposing_contact/"
    "B392_62_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p62 = json.loads(P62.read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in jnames
]
assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE
oq = int(m.jnt_qposadr[oj])

def gid(n):
    x = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, n
    )
    assert x >= 0, n
    return x

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

def gname(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or f"GEOM_{g}"
    )

def bname(g):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[g])
        ) or ""
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def local_geom_position(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

def contact_summary():
    fixed = []
    moving = []

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a
        gn = gname(g)
        bn = bname(g)

        item = {
            "geom": gn,
            "distance_mm": float(c.dist * 1000)
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(item)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(item)

    return fixed, moving

# Nominal half-size, used only for geometry diagnosis.
half_y = 17.5

results = []

print("=" * 72)
print("B392.63 OPPOSING JAW GAP AUDIT")
print("=" * 72)

for dy in [-2, 0]:

    matches = [
        x for x in p62["results"]
        if x.get("dy_mm") == dy
        and "q_open_deg" in x
    ]

    assert len(matches) == 1

    qbase = np.asarray(
        matches[0]["q_open_deg"],
        dtype=float
    )

    print(f"\n========== DY={dy:+} mm ==========")

    for angle in [45, 25, 22, 20, 19, 18, 17]:

        q = qbase.copy()
        q[5] = float(angle)

        forward(q)

        fixed_pos = np.asarray([
            local_geom_position(g)
            for g in fixed_ids
        ])

        moving_pos = np.asarray([
            local_geom_position(g)
            for g in moving_ids
        ])

        # Signed nominal gap from sphere centers to Y faces.
        # Sphere radius is subtracted to approximate surface gap.
        fixed_gap = (
            fixed_pos[:, 1] + half_y - 0.75
        )

        moving_gap = (
            half_y - moving_pos[:, 1] - 0.75
        )

        fc, mc = contact_summary()

        row = {
            "dy_mm": dy,
            "angle_deg": angle,
            "fixed_tip_local_mm":
                fixed_pos.tolist(),
            "moving_tip_local_mm":
                moving_pos.tolist(),
            "fixed_nominal_gap_mm":
                fixed_gap.tolist(),
            "moving_nominal_gap_mm":
                moving_gap.tolist(),
            "fixed_contacts": fc,
            "moving_contacts": mc
        }

        results.append(row)

        print(
            "ANGLE=", angle,
            "FIXED_GAP_MM=",
            np.round(fixed_gap, 3).tolist(),
            "MOVING_GAP_MM=",
            np.round(moving_gap, 3).tolist(),
            "CONTACTS=",
            (len(fc), len(mc))
        )

output = OUT / "B392_63_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.63",
        "results": results,
        "nominal_box_diagnostic_only": True,
        "mesh_distance_verified": False,
        "static_only": True,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("POSES:", len(results))
print("NOMINAL_BOX_DIAGNOSTIC_ONLY: True")
print("MESH_DISTANCE_VERIFIED: False")
print("STATIC_ONLY: True")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.63 COMPLETE")
