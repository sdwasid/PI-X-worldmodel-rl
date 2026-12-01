import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_35_height_search"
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

assert p32["summary"]["ik_acceptable"]

q = np.asarray(
    p32["summary"]["candidate_q_deg"],
    float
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
oq = int(m.jnt_qposadr[oj])

rec = source["records"][45]

xyz = np.asarray(rec["object_xyz"], float)
quat = np.asarray(
    rec["object_quaternion"], float
)
quat /= np.linalg.norm(quat)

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

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or f"GEOM_{gid}"
    )

def forward(angle):
    qq = q.copy()
    qq[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def contacts_at_height(height_mm):
    # Geometric relative translation:
    # move the object down when testing a
    # hypothetical upward robot translation.
    # This is NOT a dynamic robot movement.
    d.qpos[oq+2] = xyz[2] - height_mm / 1000
    mujoco.mj_forward(m, d)

    fixed = []
    moving = []
    other = []

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        robot_gid = b if a == og else a

        if robot_gid not in robot_geoms:
            continue

        body = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_BODY,
                int(m.geom_bodyid[robot_gid])
            ) or ""
        ).lower()

        name = geom_name(robot_gid).lower()
        text = name + " " + body

        entry = {
            "geom_id": robot_gid,
            "geom_name": geom_name(robot_gid),
            "distance_mm": float(c.dist * 1000)
        }

        if "fixed" in text and "jaw" in text:
            fixed.append(entry)

        elif "moving" in text and "jaw" in text:
            moving.append(entry)

        else:
            other.append(entry)

    return fixed, moving, other

results = []

print("=" * 72)
print("B392.35 HEIGHT FEASIBILITY SEARCH")
print("=" * 72)

print("HEIGHT_RANGE_MM: -10 to +15")
print("HEIGHT_STEP_MM: 1")
print("GRIPPER_RANGE_DEG: 45 to 0")
print("GRIPPER_STEP_DEG: 0.5")

for height_mm in range(-10, 16):

    first_fixed = None
    first_moving = None
    first_both = None
    first_blocker = None

    max_penetration = 0.0

    for angle in np.arange(45, -0.01, -0.5):

        forward(float(angle))

        fixed, moving, other = contacts_at_height(
            height_mm
        )

        if fixed and first_fixed is None:
            first_fixed = float(angle)

        if moving and first_moving is None:
            first_moving = float(angle)

        all_contacts = fixed + moving + other

        penetration = max(
            [0.0] + [
                max(0.0, -c["distance_mm"])
                for c in all_contacts
            ]
        )

        max_penetration = max(
            max_penetration,
            penetration
        )

        # Stop at substantial penetration.
        if penetration > 0.5:
            first_blocker = {
                "angle_deg": float(angle),
                "penetration_mm": penetration,
                "contacts": [
                    c for c in all_contacts
                    if c["distance_mm"] < -0.5
                ][:5]
            }
            break

        if fixed and moving:
            first_both = float(angle)
            break

    entry = {
        "height_offset_mm": height_mm,
        "first_fixed_angle_deg": first_fixed,
        "first_moving_angle_deg": first_moving,
        "first_both_angle_deg": first_both,
        "first_blocker": first_blocker,
        "max_penetration_mm": max_penetration
    }

    results.append(entry)

    print(
        f"HEIGHT={height_mm:+3d}mm",
        f"FIXED={first_fixed}",
        f"MOVING={first_moving}",
        f"BOTH={first_both}",
        f"MAX_PEN={max_penetration:.3f}mm"
    )

candidates = [
    r for r in results
    if r["first_both_angle_deg"] is not None
    and r["first_blocker"] is None
]

candidates.sort(
    key=lambda x: (
        x["max_penetration_mm"],
        abs(x["height_offset_mm"])
    )
)

output = OUT / "B392_35_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.35",
            "results": results,
            "candidates": candidates,
            "candidate_count": len(candidates),
            "geometric_screening_only": True,
            "ik_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("HEIGHTS_CHECKED:", len(results))
print("CANDIDATE_COUNT:", len(candidates))
print(
    "BEST_CANDIDATE:",
    candidates[0] if candidates else None
)
print("GEOMETRIC_SCREENING_ONLY: True")
print("IK_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.35 COMPLETE")
