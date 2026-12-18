import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_30_contact_search")
OUT.mkdir(parents=True, exist_ok=True)

ROOT = Path("outputs")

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

P27 = ROOT / (
    "b392_mujoco/b392_27_dynamic_descent/"
    "B392_27_RESULTS.json"
)

P28 = ROOT / (
    "b392_mujoco/b392_28_contact_reachability/"
    "B392_28_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p27 = json.loads(P27.read_text())
p28 = json.loads(P28.read_text())

assert p27["summary"]["passed"]

record = source["records"][45]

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

qids = np.array([
    int(m.jnt_qposadr[j]) for j in jids
])

joint_ranges = np.array([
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

xyz = np.asarray(record["object_xyz"], float)
quat = np.asarray(record["object_quaternion"], float)
quat /= np.linalg.norm(quat)

# Use the deepest previously validated static pose.
depth_records = p28["descent_records"]
matches = [
    r for r in depth_records
    if abs(r["descent_mm"] - 20.0) < 1e-6
]
assert len(matches) == 1

base_q = np.asarray(matches[0]["q_deg"], float)
base_q[5] = 45.0

# Enable previously excluded jaw boxes in memory.
for geom_name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, geom_name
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

def name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or f"geom_{gid}"
    )

def evaluate(q_deg):
    q_rad = np.deg2rad(q_deg)

    if np.any(q_rad < joint_ranges[:, 0]):
        return None
    if np.any(q_rad > joint_ranges[:, 1]):
        return None

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = q_rad
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

    fixed = []
    moving = []
    environment = []
    internal = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)
        dist_mm = float(c.dist * 1000)

        a_robot = a in robot_geoms
        b_robot = b in robot_geoms

        if (
            (a_robot and b in object_geoms)
            or (b_robot and a in object_geoms)
        ):
            jaw_id = a if a_robot else b
            jaw_name = name(jaw_id)

            entry = {
                "geom": jaw_name,
                "distance_mm": dist_mm
            }

            if jaw_name.startswith("fixed_jaw_"):
                fixed.append(entry)
            elif jaw_name.startswith("moving_jaw_"):
                moving.append(entry)

        elif a_robot or b_robot:
            entry = {
                "geom1": name(a),
                "geom2": name(b),
                "distance_mm": dist_mm
            }

            if a_robot and b_robot:
                internal.append(entry)
            else:
                environment.append(entry)

    return {
        "fixed": fixed,
        "moving": moving,
        "environment": environment,
        "internal": internal
    }

def minimum_distance(contacts):
    if not contacts:
        return None
    return min(c["distance_mm"] for c in contacts)

# Small local search; these are sampled configurations,
# not a verified continuous path.
offsets = [-10, -5, 0, 5, 10]
angles = np.arange(45.0, -0.01, -1.0)

candidates = []
checked = 0
open_safe = 0
fixed_touch_cases = 0
both_touch_cases = 0

print("=" * 72)
print("B392.30 LOCAL CONTACT SEARCH")
print("=" * 72)
print("BASE_Q_DEG:", base_q.tolist())

for pan_offset in offsets:
    for flex_offset in offsets:
        for roll_offset in offsets:

            q = base_q.copy()
            q[0] += pan_offset
            q[3] += flex_offset
            q[4] += roll_offset
            q[5] = 45.0

            checked += 1

            initial = evaluate(q)
            if initial is None:
                continue

            initial_contacts = (
                initial["fixed"]
                + initial["moving"]
                + initial["environment"]
                + initial["internal"]
            )

            # Require no robot penetration at the
            # starting open-gripper configuration.
            if any(
                c["distance_mm"] < -0.05
                for c in initial_contacts
            ):
                continue

            open_safe += 1

            first_fixed_angle = None
            first_moving_angle = None
            first_touch_angle = None
            first_touch_side = None
            max_penetration_mm = 0.0

            for angle in angles:
                qc = q.copy()
                qc[5] = float(angle)

                report = evaluate(qc)
                if report is None:
                    break

                fdist = minimum_distance(report["fixed"])
                mdist = minimum_distance(report["moving"])

                fixed_touch = (
                    fdist is not None and fdist <= 0.1
                )
                moving_touch = (
                    mdist is not None and mdist <= 0.1
                )

                if fixed_touch and first_fixed_angle is None:
                    first_fixed_angle = float(angle)

                if moving_touch and first_moving_angle is None:
                    first_moving_angle = float(angle)

                if first_touch_angle is None:
                    if fixed_touch or moving_touch:
                        first_touch_angle = float(angle)
                        first_touch_side = (
                            "BOTH" if fixed_touch and moving_touch
                            else "FIXED" if fixed_touch
                            else "MOVING"
                        )

                all_contacts = (
                    report["fixed"]
                    + report["moving"]
                    + report["environment"]
                    + report["internal"]
                )

                worst_pen = max(
                    [0.0] + [
                        max(0.0, -c["distance_mm"])
                        for c in all_contacts
                    ]
                )

                max_penetration_mm = max(
                    max_penetration_mm,
                    worst_pen
                )

                # Never scan through substantial
                # penetration to claim double contact.
                if worst_pen > 0.5:
                    break

                if fixed_touch and moving_touch:
                    both_touch_cases += 1
                    candidates.append({
                        "q_deg": qc.tolist(),
                        "pan_offset_deg": pan_offset,
                        "flex_offset_deg": flex_offset,
                        "roll_offset_deg": roll_offset,
                        "gripper_deg": float(angle),
                        "first_touch_angle_deg": first_touch_angle,
                        "first_touch_side": first_touch_side,
                        "fixed_min_distance_mm": fdist,
                        "moving_min_distance_mm": mdist,
                        "max_penetration_mm": max_penetration_mm,
                        "fixed_contacts": report["fixed"],
                        "moving_contacts": report["moving"],
                    })
                    break

            if first_fixed_angle is not None:
                fixed_touch_cases += 1

candidates.sort(
    key=lambda x: (
        x["max_penetration_mm"],
        abs(x["pan_offset_deg"])
        + abs(x["flex_offset_deg"])
        + abs(x["roll_offset_deg"])
    )
)

result = {
    "stage": "B392.30",
    "checked_configurations": checked,
    "open_safe_configurations": open_safe,
    "fixed_touch_cases": fixed_touch_cases,
    "double_touch_cases": both_touch_cases,
    "candidate_count": len(candidates),
    "top_candidates": candidates[:10],
    "static_contact_search_only": True,
    "continuous_path_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

path = OUT / "B392_30_RESULTS.json"
path.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== TOP CANDIDATES ==========")
for i, c in enumerate(candidates[:5], 1):
    print(f"CANDIDATE_{i}:", json.dumps(
        c, ensure_ascii=False
    ))

print("\n========== SUMMARY ==========")
print("CHECKED_CONFIGURATIONS:", checked)
print("OPEN_SAFE_CONFIGURATIONS:", open_safe)
print("FIXED_TOUCH_CASES:", fixed_touch_cases)
print("DOUBLE_TOUCH_CASES:", both_touch_cases)
print("CANDIDATE_COUNT:", len(candidates))
print("STATIC_CONTACT_SEARCH_ONLY: True")
print("CONTINUOUS_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("HARDWARE_CONNECTED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", path)
print("B392.30 COMPLETE")
