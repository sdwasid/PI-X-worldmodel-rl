import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_43_ik_retarget"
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

P39 = ROOT / (
    "b392_mujoco/b392_39_closure_validation/"
    "B392_39_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p39 = json.loads(P39.read_text())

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

q0 = np.asarray(
    p39["candidate_q_deg"], dtype=float
)

q0[5] = 45.0

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(m.jnt_qposadr[int(m.body_jntadr[ob])])

record = source["records"][45]
xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

R = np.zeros(9)
mujoco.mju_quat2Mat(R, quat)
R = R.reshape(3, 3)

shift_local_mm = np.array([0.0, 4.0, 0.0])
shift_world = R @ (shift_local_mm / 1000)

for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

tips = []

for side in ("fixed", "moving"):
    for i in (1, 2, 3):
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        assert gid >= 0
        tips.append(gid)

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def midpoint():
    return np.mean(
        [d.geom_xpos[g] for g in tips],
        axis=0
    )

forward(q0)
initial_mid = midpoint().copy()
target_mid = initial_mid + shift_world

# Solve position with first five joints.
# Keep wrist roll close to its validated orientation.
lower = []
upper = []

for j in jids[:5]:
    if m.jnt_limited[j]:
        lo, hi = np.rad2deg(m.jnt_range[j])
        lower.append(float(lo))
        upper.append(float(hi))
    else:
        lower.append(-360.0)
        upper.append(360.0)

lower = np.asarray(lower)
upper = np.asarray(upper)

def residual(x):
    q = q0.copy()
    q[:5] = x
    forward(q)

    position_error_mm = (
        midpoint() - target_mid
    ) * 1000

    # Soft regularization, not a full orientation constraint.
    joint_regularization = (
        x - q0[:5]
    ) * 0.005

    wrist_regularization = np.array([
        (x[4] - q0[4]) * 0.05
    ])

    return np.concatenate([
        position_error_mm,
        joint_regularization,
        wrist_regularization
    ])

solution = least_squares(
    residual,
    np.clip(q0[:5], lower + 1e-6, upper - 1e-6),
    bounds=(lower, upper),
    max_nfev=400,
    xtol=1e-10,
    ftol=1e-10,
    gtol=1e-10
)

q1 = q0.copy()
q1[:5] = solution.x

forward(q1)

actual_mid = midpoint().copy()

error_mm = float(
    np.linalg.norm(actual_mid - target_mid) * 1000
)

contacts = []

for c in d.contact[:d.ncon]:
    a = int(c.geom1)
    b = int(c.geom2)

    if og not in (a, b):
        continue

    other = b if a == og else a
    bid = int(m.geom_bodyid[other])

    if bid == 0:
        continue

    body = (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        ) or ""
    )

    geom = (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, other
        ) or f"GEOM_{other}"
    )

    # Exclude non-robot object-support contacts.
    robot_body = (
        "jaw" in body.lower()
        or "gripper" in body.lower()
        or "jaw" in geom.lower()
    )

    if not robot_body:
        continue

    contacts.append({
        "body": body,
        "geom": geom,
        "distance_mm": float(c.dist * 1000)
    })

max_pen = max(
    [0.0] + [
        max(0.0, -c["distance_mm"])
        for c in contacts
    ]
)

position_pass = error_mm <= 0.5
joint_pass = bool(np.all(
    q1[:5] >= lower - 1e-6
) and np.all(
    q1[:5] <= upper + 1e-6
))

open_clear = max_pen <= 0.05

result = {
    "stage": "B392.43",
    "base_q_deg": q0.tolist(),
    "candidate_q_deg": q1.tolist(),
    "shift_local_mm": shift_local_mm.tolist(),
    "target_mid_world": target_mid.tolist(),
    "actual_mid_world": actual_mid.tolist(),
    "position_error_mm": error_mm,
    "position_pass": position_pass,
    "joint_limits_pass": joint_pass,
    "open_max_penetration_mm": max_pen,
    "open_clear": open_clear,
    "open_contacts": contacts,
    "ik_solver_success": bool(solution.success),
    "position_only_ik": True,
    "orientation_verified": False,
    "full_path_verified": False,
    "closure_verified": False,
    "dynamic_grasp_verified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

output = OUT / "B392_43_RESULTS.json"
output.write_text(
    json.dumps(result, indent=2, ensure_ascii=False)
)

print("=" * 72)
print("B392.43 IK RETARGET")
print("=" * 72)

print("BASE_Q_DEG:", q0.tolist())
print("CANDIDATE_Q_DEG:", q1.tolist())
print("SHIFT_LOCAL_MM:", shift_local_mm.tolist())

print("\n========== SUMMARY ==========")
print("IK_SOLVER_SUCCESS:", solution.success)
print("POSITION_ERROR_MM:", round(error_mm, 6))
print("POSITION_PASS:", position_pass)
print("JOINT_LIMITS_PASS:", joint_pass)
print("WRIST_ROLL_CHANGE_DEG:", round(q1[4]-q0[4], 6))
print("OPEN_MAX_PEN_MM:", round(max_pen, 6))
print("OPEN_CLEAR:", open_clear)
print("OPEN_CONTACTS:", contacts)
print("POSITION_ONLY_IK: True")
print("ORIENTATION_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.43 COMPLETE")
