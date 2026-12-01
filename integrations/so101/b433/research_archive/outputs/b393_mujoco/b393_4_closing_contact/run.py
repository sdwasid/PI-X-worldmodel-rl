import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b393_mujoco/b393_4_closing_contact"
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

P74 = ROOT / (
    "b392_mujoco/"
    "b392_74_full_pose_search/"
    "B392_74_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p74 = json.loads(P74.read_text())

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

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE
oq = int(m.jnt_qposadr[oj])

g53 = 53

assert m.geom_type[g53] == mujoco.mjtGeom.mjGEOM_MESH

mesh_id = int(m.geom_dataid[g53])

start = int(m.mesh_vertadr[mesh_id])
count = int(m.mesh_vertnum[mesh_id])

verts = np.asarray(
    m.mesh_vert[start:start+count],
    dtype=float
)

qbase = np.asarray(
    p74["best_screening_candidate"]["q_open_deg"],
    dtype=float
)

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

def forward(angle):
    q = qbase.copy()
    q[5] = float(angle)

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def mesh_aabb():
    pos = np.asarray(d.geom_xpos[g53])
    rotg = np.asarray(
        d.geom_xmat[g53]
    ).reshape(3, 3)

    world = verts @ rotg.T + pos
    local = (world - xyz) @ R

    mm = local * 1000

    return mm.min(axis=0), mm.max(axis=0)

def contact_summary():
    fixed = []
    moving = []
    geom53 = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a

        gn = gname(g)
        bn = bname(g)

        if c.dist > 0:
            continue

        pen = max(
            0.0, -float(c.dist)*1000
        )

        if gn.startswith("fixed_jaw"):
            fixed.append(pen)

        if (
            "moving_jaw" in gn
            or "moving_jaw" in bn
        ):
            moving.append(pen)

        if g == g53:
            geom53.append(pen)

    return {
        "fixed": len(fixed),
        "moving": len(moving),
        "geom53": len(geom53),
        "fixed_max_pen_mm": max(fixed, default=0),
        "moving_max_pen_mm": max(moving, default=0),
        "geom53_max_pen_mm": max(geom53, default=0)
    }

rows = []

print("=" * 72)
print("B393.4 CLOSING CONTACT SCAN")
print("=" * 72)

for angle in np.arange(45.0, 14.999, -0.5):

    forward(angle)

    vmin, vmax = mesh_aabb()

    gap_y = float(vmin[1] - 17.5)

    c = contact_summary()

    row = {
        "angle_deg": float(angle),
        "geom53_min_y_mm": float(vmin[1]),
        "geom53_max_y_mm": float(vmax[1]),
        "geom53_aabb_gap_y_mm": gap_y,
        **c
    }

    rows.append(row)

    if (
        abs(angle-round(angle)) < 1e-9
        or c["geom53"] > 0
        or c["fixed"] > 0
    ):
        print(
            f"ANGLE={angle:5.1f}",
            f"GAP_Y={gap_y:8.3f}",
            f"FIXED={c['fixed']}",
            f"MOVING={c['moving']}",
            f"GEOM53={c['geom53']}",
            f"G53_PEN={c['geom53_max_pen_mm']:.3f}"
        )

def first(condition):
    for r in rows:
        if condition(r):
            return r["angle_deg"]
    return None

first_aabb = first(
    lambda r: r["geom53_aabb_gap_y_mm"] <= 0
)

first_g53 = first(
    lambda r: r["geom53"] > 0
)

first_fixed = first(
    lambda r: r["fixed"] > 0
)

first_moving = first(
    lambda r: r["moving"] > 0
)

first_dual = first(
    lambda r: r["fixed"] > 0 and r["moving"] > 0
)

report = {
    "stage": "B393.4",
    "rows": rows,
    "first_geom53_aabb_y_overlap_deg": first_aabb,
    "first_geom53_actual_contact_deg": first_g53,
    "first_fixed_contact_deg": first_fixed,
    "first_moving_contact_deg": first_moving,
    "first_dual_contact_deg": first_dual,
    "static_scan_only": True,
    "full_collision_path_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

output = OUT / "B393_4_RESULTS.json"

output.write_text(
    json.dumps(report, indent=2)
)

print("\n========== SUMMARY ==========")
print("FIRST_G53_AABB_OVERLAP:", first_aabb)
print("FIRST_G53_ACTUAL_CONTACT:", first_g53)
print("FIRST_FIXED_CONTACT:", first_fixed)
print("FIRST_MOVING_CONTACT:", first_moving)
print("FIRST_DUAL_CONTACT:", first_dual)
print("STATIC_SCAN_ONLY: True")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B393.4 COMPLETE")
