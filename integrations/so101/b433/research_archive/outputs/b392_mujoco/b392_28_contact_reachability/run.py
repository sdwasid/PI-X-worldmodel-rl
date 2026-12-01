import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_28_contact_reachability")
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
    "b392_27_dynamic_descent/"
    "B392_27_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())

assert previous["summary"]["passed"]

record = source["records"][45]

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

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

limits = np.array([
    m.jnt_range[j]
    for j in jids
])

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

start_q = np.deg2rad(np.asarray(
    previous["summary"]["final_q_deg"],
    dtype=float
))

gripper_q = float(start_q[5])

tip_ids = []

for side in ("fixed", "moving"):
    for i in (1, 2, 3):
        gid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        assert gid >= 0
        tip_ids.append(gid)

robot_bodies = {
    int(m.jnt_bodyid[j])
    for j in jids
}

for bid in range(1, m.nbody):
    parent = int(m.body_parentid[bid])
    while parent > 0:
        if parent in robot_bodies:
            robot_bodies.add(bid)
            break
        parent = int(m.body_parentid[parent])

robot_geoms = {
    gid for gid in range(m.ngeom)
    if int(m.geom_bodyid[gid]) in robot_bodies
}

object_geoms = {
    gid for gid in range(m.ngeom)
    if int(m.geom_bodyid[gid]) == ob
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

# Enable the two excluded jaw collision geoms
# in memory only. Original XML remains unchanged.
for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or f"geom_{gid}"
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = q
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def tip_center(q):
    forward(q)
    return np.mean(
        [d.geom_xpos[g].copy() for g in tip_ids],
        axis=0
    )

def contacts(q):
    forward(q)

    result = {
        "object": [],
        "environment": [],
        "internal": []
    }

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        category = None

        if ((ar and b in object_geoms)
            or (br and a in object_geoms)):
            category = "object"

        elif ((ar and b in env_geoms)
              or (br and a in env_geoms)):
            category = "environment"

        elif ar and br:
            category = "internal"

        if category is None:
            continue

        result[category].append({
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "distance_mm": float(c.dist * 1000),
            "penetration_mm": float(
                max(0, -c.dist * 1000)
            )
        })

    return result

def jacobian(q):
    J = np.zeros((3, 5))
    eps = 1e-5

    for i in range(5):
        qp = q.copy()
        qm = q.copy()
        qp[i] += eps
        qm[i] -= eps
        J[:, i] = (
            tip_center(qp) - tip_center(qm)
        ) / (2 * eps)

    return J

def solve_target(q0, target):
    q = q0.copy()

    for iteration in range(60):
        error = target - tip_center(q)

        if np.linalg.norm(error) < 0.00015:
            return q, None

        J = jacobian(q)
        damping = 0.02

        dq = J.T @ np.linalg.solve(
            J @ J.T + damping**2 * np.eye(3),
            error
        )

        dq = np.clip(
            dq,
            -np.deg2rad(0.5),
            np.deg2rad(0.5)
        )

        q[:5] += dq
        q[5] = gripper_q

        if np.any(q < limits[:, 0]) or np.any(
            q > limits[:, 1]
        ):
            return None, "JOINT_LIMIT"

    return None, "IK_NOT_CONVERGED"

def penetrating(report, threshold_mm=0.05):
    return [
        (category, c)
        for category in ("object", "environment", "internal")
        for c in report[category]
        if c["penetration_mm"] > threshold_mm
    ]

def contact_sides(report, tolerance_mm=0.1):
    fixed = []
    moving = []

    for c in report["object"]:
        if c["distance_mm"] > tolerance_mm:
            continue

        names = (c["geom1"], c["geom2"])

        if any(n.startswith("fixed_jaw_") for n in names):
            fixed.append(c)

        if any(n.startswith("moving_jaw_") for n in names):
            moving.append(c)

    return fixed, moving

step_mm = 0.5
max_extra_descent_mm = 20.0
max_steps = int(max_extra_descent_mm / step_mm)

q = start_q.copy()
initial_center = tip_center(q)

descent_records = []
closure_results = []
failure = None
first_blocking_contact = None

print("=" * 76)
print("B392.28 CONTACT REACHABILITY SCAN")
print("=" * 76)
print("START_Q_DEG:", np.rad2deg(q).tolist())
print("MAX_EXTRA_DESCENT_MM:", max_extra_descent_mm)
print("DESCENT_STEP_MM:", step_mm)

# Include the current pose, followed by safe descent poses.
safe_poses = [(0.0, q.copy())]

for step in range(1, max_steps + 1):
    descent_mm = step * step_mm

    target = initial_center.copy()
    target[2] -= descent_mm / 1000

    candidate, reason = solve_target(q, target)

    if reason:
        failure = reason
        break

    # Audit intermediate joint configurations.
    max_delta_deg = float(np.max(
        np.abs(np.rad2deg(candidate - q))
    ))
    subdivisions = max(
        1, int(np.ceil(max_delta_deg / 0.25))
    )

    blocked = False

    for k in range(1, subdivisions + 1):
        qi = q + (candidate - q) * (
            k / subdivisions
        )

        report = contacts(qi)

        # Treat any robot-object contact as a
        # pre-contact stop. Do not push through it.
        object_touch = [
            c for c in report["object"]
            if c["distance_mm"] <= 0.1
        ]

        dangerous = penetrating(report)

        if object_touch or dangerous:
            failure = "PRECONTACT_OR_COLLISION"
            first_blocking_contact = {
                "descent_mm": descent_mm,
                "object_touch": object_touch[:10],
                "penetration": dangerous[:10]
            }
            blocked = True
            break

    if blocked:
        break

    q = candidate
    safe_poses.append((descent_mm, q.copy()))

    descent_records.append({
        "descent_mm": descent_mm,
        "q_deg": np.rad2deg(q).tolist()
    })

    print(
        f"SAFE_DESCENT={descent_mm:.1f}mm"
    )

# At each safe pose, scan gripper closure
# without physically moving the robot.
for descent_mm, base_q in safe_poses:

    first_fixed = None
    first_moving = None
    first_both = None
    first_environment = None
    first_penetration = None

    for angle in np.linspace(45.0, 0.0, 91):
        qc = base_q.copy()
        qc[5] = np.deg2rad(float(angle))

        report = contacts(qc)

        fixed, moving = contact_sides(report)

        if fixed and first_fixed is None:
            first_fixed = float(angle)

        if moving and first_moving is None:
            first_moving = float(angle)

        if fixed and moving and first_both is None:
            first_both = float(angle)

        if (
            report["environment"]
            and first_environment is None
        ):
            touching_env = [
                c for c in report["environment"]
                if c["distance_mm"] <= 0.1
            ]
            if touching_env:
                first_environment = {
                    "angle_deg": float(angle),
                    "contacts": touching_env[:5]
                }

        bad = penetrating(report)

        if bad:
            first_penetration = {
                "angle_deg": float(angle),
                "contacts": bad[:5]
            }
            break

    entry = {
        "descent_mm": descent_mm,
        "first_fixed_contact_angle_deg": first_fixed,
        "first_moving_contact_angle_deg": first_moving,
        "first_both_contact_angle_deg": first_both,
        "first_environment_contact": first_environment,
        "first_penetration": first_penetration
    }

    closure_results.append(entry)

    print(
        "CLOSURE_SCAN:",
        f"DESCENT={descent_mm:.1f}mm",
        f"FIXED={first_fixed}",
        f"MOVING={first_moving}",
        f"BOTH={first_both}",
        f"BLOCKED={first_penetration is not None}"
    )

both_candidates = [
    x for x in closure_results
    if x["first_both_contact_angle_deg"] is not None
]

summary = {
    "stage": "B392.28",
    "safe_extra_descent_mm": safe_poses[-1][0],
    "descent_failure_reason": failure,
    "first_blocking_contact": first_blocking_contact,
    "double_contact_candidate_count": len(both_candidates),
    "double_contact_candidates": both_candidates[:10],
    "contact_model_validated": False,
    "static_contact_scan_only": True,
    "dynamic_descent_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

output = OUT / "B392_28_RESULTS.json"

output.write_text(json.dumps({
    "summary": summary,
    "descent_records": descent_records,
    "closure_results": closure_results
}, indent=2, ensure_ascii=False))

print("\n========== SUMMARY ==========")
for key, value in summary.items():
    print(f"{key.upper()}: {value}")

print("RESULT_FILE:", output)
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.28 COMPLETE")
