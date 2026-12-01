import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_53_center_ik"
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

P52 = ROOT / (
    "b392_mujoco/b392_52_center_alignment/"
    "B392_52_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p52 = json.loads(P52.read_text())

assert p52["top_candidates"]

candidate = p52["top_candidates"][0]

q0 = np.asarray(candidate["q_deg"], dtype=float)

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"], dtype=float
)

object_quat = np.asarray(
    record["object_quaternion"], dtype=float
)

object_quat /= np.linalg.norm(object_quat)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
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
    for name in names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

def gid(name):
    result = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert result >= 0, name
    return result

fixed_ids = [
    gid(f"fixed_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

moving_ids = [
    gid(f"moving_jaw_sph_tip{i}")
    for i in (1, 2, 3)
]

object_gid = gid("b386_object_geom")

object_bid = int(m.geom_bodyid[object_gid])
object_jid = int(m.body_jntadr[object_bid])

assert object_jid >= 0
assert m.jnt_type[object_jid] == mujoco.mjtJoint.mjJNT_FREE

object_qadr = int(m.jnt_qposadr[object_jid])

Rflat = np.zeros(9)
mujoco.mju_quat2Mat(Rflat, object_quat)
R = Rflat.reshape(3, 3)

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[object_qadr:object_qadr+3] = object_xyz
    d.qpos[object_qadr+3:object_qadr+7] = object_quat

    mujoco.mj_forward(m, d)

def center(ids):
    return np.mean(
        [d.geom_xpos[i].copy() for i in ids],
        axis=0
    )

def geometry(q):
    forward(q)

    fc = center(fixed_ids)
    mc = center(moving_ids)

    midpoint = (fc + mc) / 2

    midpoint_local = (
        R.T @ (midpoint - object_xyz)
    ) * 1000

    delta_local = R.T @ (mc - fc) * 1000

    return midpoint_local, delta_local

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"GEOM_{i}"
    )

def body_name(i):
    bid = int(m.geom_bodyid[i])
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        ) or ""
    )

def collision_report(q):
    forward(q)

    rows = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if object_gid not in (a, b):
            continue

        other = b if a == object_gid else a

        gn = geom_name(other)
        bn = body_name(other)

        if gn.startswith("fixed_jaw"):
            side = "FIXED"
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            side = "MOVING"
        else:
            side = "OTHER"

        rows.append({
            "side": side,
            "geom": gn,
            "distance_mm": float(c.dist * 1000)
        })

    fixed = [r for r in rows if r["side"] == "FIXED"]
    moving = [r for r in rows if r["side"] == "MOVING"]

    max_pen = max(
        [0.0] + [
            max(0.0, -r["distance_mm"])
            for r in rows
        ]
    )

    return {
        "fixed_count": len(fixed),
        "moving_count": len(moving),
        "other_count": sum(
            r["side"] == "OTHER"
            for r in rows
        ),
        "max_object_penetration_mm": max_pen,
        "contacts": rows
    }

baseline_mid, baseline_delta = geometry(q0)

# Preserve the original candidate's grasp height.
target_local = np.array([
    0.0,
    0.0,
    baseline_mid[2]
])

lower = []
upper = []

for j, initial in zip(jids[:3], q0[:3]):
    if m.jnt_limited[j]:
        lo, hi = np.rad2deg(m.jnt_range[j])
    else:
        lo, hi = initial - 45, initial + 45

    lower.append(lo)
    upper.append(hi)

lower = np.asarray(lower)
upper = np.asarray(upper)

assert np.all(q0[:3] >= lower)
assert np.all(q0[:3] <= upper)

def residual(x):
    q = q0.copy()
    q[:3] = x

    midpoint, _ = geometry(q)

    return midpoint - target_local

sol = least_squares(
    residual,
    q0[:3],
    bounds=(lower, upper),
    max_nfev=300,
    xtol=1e-11,
    ftol=1e-11,
    gtol=1e-11
)

q1 = q0.copy()
q1[:3] = sol.x

final_mid, final_delta = geometry(q1)

baseline_collision = collision_report(q0)
final_collision = collision_report(q1)

position_error = float(
    np.linalg.norm(final_mid - target_local)
)

limits_pass = bool(
    np.all(q1[:3] >= lower - 1e-8)
    and np.all(q1[:3] <= upper + 1e-8)
)

position_pass = bool(position_error <= 1.0)

print("=" * 72)
print("B392.53 GRASP CENTER IK RETARGET")
print("=" * 72)

print("\n========== BASELINE ==========")
print("Q_DEG:", np.round(q0, 5).tolist())
print(
    "MIDPOINT_LOCAL_MM:",
    np.round(baseline_mid, 4).tolist()
)
print(
    "DELTA_LOCAL_MM:",
    np.round(baseline_delta, 4).tolist()
)
print("COLLISION:", baseline_collision)

print("\n========== IK RESULT ==========")
print("SOLVER_SUCCESS:", bool(sol.success))
print("SOLVER_MESSAGE:", sol.message)
print("Q_DEG:", np.round(q1, 5).tolist())
print(
    "TARGET_LOCAL_MM:",
    np.round(target_local, 4).tolist()
)
print(
    "MIDPOINT_LOCAL_MM:",
    np.round(final_mid, 4).tolist()
)
print(
    "DELTA_LOCAL_MM:",
    np.round(final_delta, 4).tolist()
)
print("POSITION_ERROR_MM:", round(position_error, 6))
print("POSITION_PASS:", position_pass)
print("JOINT_LIMITS_PASS:", limits_pass)

print("\n========== COLLISION ==========")
print("FIXED_CONTACTS:", final_collision["fixed_count"])
print("MOVING_CONTACTS:", final_collision["moving_count"])
print("OTHER_CONTACTS:", final_collision["other_count"])
print(
    "MAX_OBJECT_PENETRATION_MM:",
    round(
        final_collision["max_object_penetration_mm"],
        6
    )
)

for c in final_collision["contacts"]:
    print(
        "CONTACT:",
        c["side"],
        c["geom"],
        round(c["distance_mm"], 6)
    )

output = OUT / "B392_53_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.53",
        "baseline_q_deg": q0.tolist(),
        "candidate_q_deg": q1.tolist(),
        "target_local_mm": target_local.tolist(),
        "baseline_midpoint_local_mm":
            baseline_mid.tolist(),
        "candidate_midpoint_local_mm":
            final_mid.tolist(),
        "baseline_delta_local_mm":
            baseline_delta.tolist(),
        "candidate_delta_local_mm":
            final_delta.tolist(),
        "solver_success": bool(sol.success),
        "solver_message": sol.message,
        "position_error_mm": position_error,
        "position_pass": position_pass,
        "joint_limits_pass": limits_pass,
        "baseline_collision": baseline_collision,
        "candidate_collision": final_collision,
        "position_only_ik": True,
        "orientation_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("IK_SOLVER_SUCCESS:", bool(sol.success))
print("POSITION_ERROR_MM:", round(position_error, 6))
print("POSITION_PASS:", position_pass)
print("JOINT_LIMITS_PASS:", limits_pass)
print(
    "DUAL_CONTACT:",
    final_collision["fixed_count"] > 0
    and final_collision["moving_count"] > 0
)
print("POSITION_ONLY_IK: True")
print("ORIENTATION_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.53 COMPLETE")
