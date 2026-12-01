import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_32_translation_ik"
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

P28 = ROOT / (
    "b392_mujoco/b392_28_contact_reachability/"
    "B392_28_RESULTS.json"
)

P31 = ROOT / (
    "b392_mujoco/b392_31_fixed_contact/"
    "B392_31_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p28 = json.loads(P28.read_text())
p31 = json.loads(P31.read_text())

assert p28["summary"]["safe_extra_descent_mm"] >= 20

candidates = p31["top_translation_candidates"]

assert any(
    abs(c["dx_mm"]) < 1e-9
    and abs(c["dy_mm"] - 4.0) < 1e-9
    for c in candidates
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
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joint_names
]

assert all(j >= 0 for j in jids)

qids = np.array([
    int(m.jnt_qposadr[j]) for j in jids
])

limits = np.array([
    m.jnt_range[j] for j in jids
])

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

rec = source["records"][45]

xyz = np.asarray(rec["object_xyz"], float)
quat = np.asarray(rec["object_quaternion"], float)
quat /= np.linalg.norm(quat)

tip_ids = {
    side: [
        mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]
    for side in ("fixed", "moving")
}

assert all(
    gid >= 0
    for ids in tip_ids.values()
    for gid in ids
)

# Enable the previously excluded jaw boxes
# in memory only.
for n in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, n
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

robot_bodies = {
    int(m.jnt_bodyid[j]) for j in jids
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

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or str(gid)
    )

def forward(q_deg):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q_deg)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def get_tips():
    return {
        side: np.array([
            d.geom_xpos[g].copy()
            for g in ids
        ])
        for side, ids in tip_ids.items()
    }

def collision_report():
    report = {
        "object": [],
        "environment": [],
        "internal": []
    }

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        category = None

        if (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            category = "object"

        elif (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            category = "environment"

        elif ar and br:
            category = "internal"

        if category is None:
            continue

        report[category].append({
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "distance_mm": float(c.dist * 1000)
        })

    return report

def bad_contacts(report, threshold_mm=0.05):
    return [
        {"category": category, **c}
        for category, entries in report.items()
        for c in entries
        if c["distance_mm"] < -threshold_mm
    ]

matches = [
    r for r in p28["descent_records"]
    if abs(r["descent_mm"] - 20.0) < 1e-6
]
assert len(matches) == 1

base_q = np.asarray(matches[0]["q_deg"], float)
base_q[5] = 45.0

forward(base_q)

base_tips = get_tips()
base_points = np.vstack([
    base_tips["fixed"],
    base_tips["moving"]
])

object_R = d.geom_xmat[og].reshape(3, 3).copy()

shift_local = np.array([0.0, 0.004, 0.0])
shift_world = object_R @ shift_local

target_points = base_points + shift_world

# Match all six tip positions rather than only
# their midpoint. This reduces unintended
# gripper rotation during IK.
def residual(q5):
    q = base_q.copy()
    q[:5] = q5

    forward(q)
    tips = get_tips()

    current = np.vstack([
        tips["fixed"],
        tips["moving"]
    ])

    position_error_mm = (
        (current - target_points).ravel() * 1000
    )

    regularization = (
        (q5 - base_q[:5]) * 0.02
    )

    return np.concatenate([
        position_error_mm,
        regularization
    ])

solution = least_squares(
    residual,
    base_q[:5],
    bounds=(
        np.rad2deg(limits[:5, 0]),
        np.rad2deg(limits[:5, 1])
    ),
    max_nfev=300,
    xtol=1e-10,
    ftol=1e-10,
    gtol=1e-10
)

candidate_q = base_q.copy()
candidate_q[:5] = solution.x

forward(candidate_q)

new_tips = get_tips()
new_points = np.vstack([
    new_tips["fixed"],
    new_tips["moving"]
])

tip_errors_mm = (
    np.linalg.norm(
        new_points - target_points,
        axis=1
    ) * 1000
)

max_tip_error = float(tip_errors_mm.max())
mean_tip_error = float(tip_errors_mm.mean())

print("=" * 72)
print("B392.32 TRANSLATION IK VALIDATION")
print("=" * 72)
print("BASE_Q_DEG:", base_q.tolist())
print("SHIFT_LOCAL_MM:", [0, 4, 0])
print(
    "SHIFT_WORLD_MM:",
    (shift_world * 1000).tolist()
)
print("IK_SUCCESS:", bool(solution.success))
print("IK_MESSAGE:", solution.message)
print("CANDIDATE_Q_DEG:", candidate_q.tolist())
print("MAX_TIP_ERROR_MM:", max_tip_error)
print("MEAN_TIP_ERROR_MM:", mean_tip_error)

# Verify the continuous joint-space interpolation.
max_joint_delta = float(np.max(
    np.abs(candidate_q - base_q)
))

segments = max(
    1, int(np.ceil(max_joint_delta / 0.1))
)

first_path_blocker = None

for i in range(segments + 1):
    alpha = i / segments

    q = (
        base_q * (1 - alpha)
        + candidate_q * alpha
    )

    forward(q)
    bad = bad_contacts(collision_report())

    if bad:
        first_path_blocker = {
            "alpha": alpha,
            "q_deg": q.tolist(),
            "contacts": bad[:10]
        }
        break

path_clear = first_path_blocker is None

# Scan closure only if the IK and
# approach path are acceptable.
ik_acceptable = (
    bool(solution.success)
    and max_tip_error <= 0.5
)

first_fixed = None
first_moving = None
first_both = None
first_closure_blocker = None

closure_records = []

if ik_acceptable and path_clear:

    for angle in np.arange(45.0, -0.01, -0.25):

        q = candidate_q.copy()
        q[5] = float(angle)

        forward(q)
        report = collision_report()

        fixed_contacts = []
        moving_contacts = []

        for c in report["object"]:
            if c["distance_mm"] > 0.1:
                continue

            names = (
                c["geom1"],
                c["geom2"]
            )

            if any(
                n.startswith("fixed_jaw_")
                for n in names
            ):
                fixed_contacts.append(c)

            if any(
                n.startswith("moving_jaw_")
                for n in names
            ):
                moving_contacts.append(c)

        if fixed_contacts and first_fixed is None:
            first_fixed = float(angle)

        if moving_contacts and first_moving is None:
            first_moving = float(angle)

        bad = bad_contacts(report)

        closure_records.append({
            "angle_deg": float(angle),
            "fixed_contact_count": len(fixed_contacts),
            "moving_contact_count": len(moving_contacts),
            "bad_contact_count": len(bad)
        })

        if bad:
            first_closure_blocker = {
                "angle_deg": float(angle),
                "contacts": bad[:10]
            }
            break

        if fixed_contacts and moving_contacts:
            first_both = float(angle)
            break

result = {
    "stage": "B392.32",
    "ik_success": bool(solution.success),
    "ik_acceptable": ik_acceptable,
    "max_tip_error_mm": max_tip_error,
    "mean_tip_error_mm": mean_tip_error,
    "base_q_deg": base_q.tolist(),
    "candidate_q_deg": candidate_q.tolist(),
    "shift_local_mm": [0, 4, 0],
    "shift_world_mm": (
        shift_world * 1000
    ).tolist(),
    "path_clear": path_clear,
    "first_path_blocker": first_path_blocker,
    "first_fixed_contact_angle_deg": first_fixed,
    "first_moving_contact_angle_deg": first_moving,
    "first_both_contact_angle_deg": first_both,
    "first_closure_blocker": first_closure_blocker,
    "static_scan_only": True,
    "dynamic_motion_verified": False,
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

output = OUT / "B392_32_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "summary": result,
            "closure_records": closure_records
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")

for key, value in result.items():
    print(f"{key.upper()}: {value}")

print("RESULT_FILE:", output)
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B392.32 COMPLETE")
