import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_73_grasp_replanning"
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

xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"], dtype=float
)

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

def gid(name):
    g = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )
    assert g >= 0, name
    return g

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def local_pos(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

def local_rot(g):
    return R.T @ (
        d.geom_xmat[g].reshape(3, 3)
    )

base = next(
    r for r in p62["results"]
    if r["dy_mm"] == -2
)

q = np.asarray(
    base["q_open_deg"],
    dtype=float
)

q[5] = 19.0
forward(q)

fixed = np.array([
    local_pos(g) for g in fixed_ids
])

moving = np.array([
    local_pos(g) for g in moving_ids
])

fixed_center = fixed.mean(axis=0)
moving_center = moving.mean(axis=0)

closing_direction = (
    fixed_center - moving_center
)

closing_direction /= np.linalg.norm(
    closing_direction
)

print("=" * 72)
print("B392.73 GRASP REPLANNING BASELINE")
print("=" * 72)

print(
    "OBJECT_WORLD_XYZ_M:",
    np.round(xyz, 6).tolist()
)

print(
    "OBJECT_WORLD_QUAT:",
    np.round(quat, 6).tolist()
)

print(
    "OBJECT_ROTATION_MATRIX:",
    np.round(R, 6).tolist()
)

print(
    "OBJECT_LOCAL_X_WORLD:",
    np.round(R[:, 0], 6).tolist()
)

print(
    "OBJECT_LOCAL_Y_WORLD:",
    np.round(R[:, 1], 6).tolist()
)

print(
    "OBJECT_LOCAL_Z_WORLD:",
    np.round(R[:, 2], 6).tolist()
)

print(
    "FIXED_CENTER_LOCAL_MM:",
    np.round(fixed_center, 3).tolist()
)

print(
    "MOVING_CENTER_LOCAL_MM:",
    np.round(moving_center, 3).tolist()
)

print(
    "CLOSING_DIRECTION_LOCAL:",
    np.round(
        closing_direction, 6
    ).tolist()
)

print("\n========== JOINT LIMITS ==========")

joint_limits = []

for name, jid in zip(jnames, jids):

    limited = bool(m.jnt_limited[jid])

    limits = (
        np.rad2deg(m.jnt_range[jid]).tolist()
        if limited
        else None
    )

    print(
        name,
        "LIMITED=", limited,
        "RANGE_DEG=", limits
    )

    joint_limits.append({
        "joint": name,
        "limited": limited,
        "range_deg": limits
    })

report = {
    "stage": "B392.73",
    "object_world_xyz_m": xyz.tolist(),
    "object_world_quaternion": quat.tolist(),
    "object_rotation_matrix": R.tolist(),
    "fixed_center_local_mm":
        fixed_center.tolist(),
    "moving_center_local_mm":
        moving_center.tolist(),
    "closing_direction_local":
        closing_direction.tolist(),
    "joint_limits": joint_limits,
    "grasp_replanning_executed": False,
    "force_closure_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

output = OUT / "B392_73_RESULTS.json"

output.write_text(
    json.dumps(report, indent=2)
)

print("\n========== SUMMARY ==========")
print("JOINTS:", len(joint_limits))
print("GRASP_REPLANNING_EXECUTED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.73 COMPLETE")
