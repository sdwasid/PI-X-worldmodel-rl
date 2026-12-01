import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_48_gripper_geometry"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

P39 = ROOT / (
    "b392_mujoco/b392_39_closure_validation/"
    "B392_39_RESULTS.json"
)

p39 = json.loads(P39.read_text())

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
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joint_names
]

assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

q0 = np.asarray(
    p39["candidate_q_deg"],
    dtype=float
)

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        )
        or f"GEOM_{gid}"
    )

def body_name(bid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        )
        or f"BODY_{bid}"
    )

def forward(angle):
    q = q0.copy()
    q[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)

    mujoco.mj_forward(m, d)

def get_geom(gid):
    bid = int(m.geom_bodyid[gid])

    return {
        "name": geom_name(gid),
        "body": body_name(bid),
        "type": int(m.geom_type[gid]),
        "size": m.geom_size[gid].tolist(),
        "local_pos": m.geom_pos[gid].tolist(),
        "world_pos": d.geom_xpos[gid].tolist(),
        "contype": int(m.geom_contype[gid]),
        "conaffinity": int(m.geom_conaffinity[gid])
    }

fixed_ids = []
moving_ids = []

for gid in range(m.ngeom):
    gn = geom_name(gid).lower()
    bn = body_name(
        int(m.geom_bodyid[gid])
    ).lower()

    if gn.startswith("fixed_jaw"):
        fixed_ids.append(gid)

    if "moving_jaw" in gn or "moving_jaw" in bn:
        moving_ids.append(gid)

print("=" * 72)
print("B392.48 GRIPPER GEOMETRY AUDIT")
print("=" * 72)

print("\n========== GRIPPER JOINT ==========")

gj = jids[5]

print("JOINT_NAME:", joint_names[5])
print("JOINT_TYPE:", int(m.jnt_type[gj]))
print("JOINT_AXIS:", m.jnt_axis[gj].tolist())
print("JOINT_POS:", m.jnt_pos[gj].tolist())
print("JOINT_LIMITED:", bool(m.jnt_limited[gj]))
print(
    "JOINT_RANGE_DEG:",
    np.rad2deg(m.jnt_range[gj]).tolist()
)

print("\n========== COLLISION GEOMS ==========")

forward(45.0)

for gid in fixed_ids + moving_ids:
    g = get_geom(gid)

    print(
        g["name"],
        "BODY=", g["body"],
        "TYPE=", g["type"],
        "SIZE=", np.round(g["size"], 5).tolist(),
        "LOCAL_POS=", np.round(
            g["local_pos"], 5
        ).tolist(),
        "CONTYPE=", g["contype"],
        "CONAFFINITY=", g["conaffinity"]
    )

results = []

print("\n========== TIP POSITIONS ==========")

for angle in [45, 30, 25, 20, 18, 17, 16, 15, 10, 5, 0]:
    forward(float(angle))

    fixed = []
    moving = []

    for side in ("fixed", "moving"):
        for i in (1, 2, 3):
            name = f"{side}_jaw_sph_tip{i}"

            gid = mujoco.mj_name2id(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                name
            )

            assert gid >= 0

            pos = d.geom_xpos[gid].copy()

            if side == "fixed":
                fixed.append(pos)
            else:
                moving.append(pos)

    fixed = np.asarray(fixed)
    moving = np.asarray(moving)

    fixed_center = fixed.mean(axis=0)
    moving_center = moving.mean(axis=0)

    delta_mm = (
        moving_center - fixed_center
    ) * 1000

    print(
        f"ANGLE={angle:5.1f}",
        "FIXED_CENTER=",
        np.round(fixed_center * 1000, 3).tolist(),
        "MOVING_CENTER=",
        np.round(moving_center * 1000, 3).tolist(),
        "DELTA_XYZ_MM=",
        np.round(delta_mm, 3).tolist()
    )

    results.append({
        "angle_deg": float(angle),
        "fixed_center_world": fixed_center.tolist(),
        "moving_center_world": moving_center.tolist(),
        "delta_xyz_mm": delta_mm.tolist()
    })

output = OUT / "B392_48_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.48",
        "fixed_geoms": len(fixed_ids),
        "moving_geoms": len(moving_ids),
        "gripper_joint_axis": m.jnt_axis[gj].tolist(),
        "gripper_joint_pos": m.jnt_pos[gj].tolist(),
        "records": results,
        "static_geometry_only": True,
        "model_modified": False,
        "hardware_connected": False,
        "torque_enable": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("FIXED_GEOM_COUNT:", len(fixed_ids))
print("MOVING_GEOM_COUNT:", len(moving_ids))
print("STATIC_GEOMETRY_ONLY: True")
print("MODEL_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.48 COMPLETE")
