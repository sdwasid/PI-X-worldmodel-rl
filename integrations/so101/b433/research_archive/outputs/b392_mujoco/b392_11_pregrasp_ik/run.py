import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_11_pregrasp_ik")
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

REPAIR = Path(
    "outputs/b392_mujoco/"
    "b392_8_goal_repair/"
    "B392_8_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
repair = json.loads(REPAIR.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

assert repair["best"] is not None

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        n
    )
    for n in joint_names
]

assert all(j >= 0 for j in jids)

qids = np.array(
    [int(m.jnt_qposadr[j]) for j in jids],
    dtype=int
)

dofids = np.array(
    [int(m.jnt_dofadr[j]) for j in jids],
    dtype=int
)

limits = np.array(
    [m.jnt_range[j] for j in jids]
)

site_id = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_SITE,
    "gripperframe"
)

assert site_id >= 0

object_geom = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert object_geom >= 0

object_body = int(m.geom_bodyid[object_geom])
object_joint = int(m.body_jntadr[object_body])
object_qadr = int(m.jnt_qposadr[object_joint])

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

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
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

tip_geoms = {
    i for i in robot_geoms
    if (
        geom_name(i).startswith("fixed_jaw_sph_tip")
        or geom_name(i).startswith("moving_jaw_sph_tip")
    )
}

fixed_tips = sorted(
    i for i in tip_geoms
    if geom_name(i).startswith("fixed_jaw_sph_tip")
)

moving_tips = sorted(
    i for i in tip_geoms
    if geom_name(i).startswith("moving_jaw_sph_tip")
)

assert len(fixed_tips) == 3
assert len(moving_tips) == 3

environment_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

object_quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

object_quat /= np.linalg.norm(object_quat)

def forward(q_deg):

    q_deg = np.asarray(q_deg, dtype=float)

    d.qpos[:] = m.qpos0
    d.qpos[qids] = np.deg2rad(q_deg)

    d.qpos[object_qadr:object_qadr+3] = object_xyz
    d.qpos[object_qadr+3:object_qadr+7] = object_quat

    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

def tip_gaps():

    center = d.geom_xpos[object_geom].copy()
    rotation = d.geom_xmat[object_geom].reshape(3, 3)
    half = m.geom_size[object_geom].copy()

    result = {}

    for gid in sorted(tip_geoms):

        p = d.geom_xpos[gid]
        local = rotation.T @ (p - center)

        outside = np.maximum(
            np.abs(local) - half,
            0.0
        )

        signed = (
            np.linalg.norm(outside)
            + min(
                float(np.max(np.abs(local) - half)),
                0.0
            )
        )

        gap = (
            signed - float(m.geom_size[gid][0])
        ) * 1000

        result[geom_name(gid)] = float(gap)

    return result

def collision_check(q_deg):

    forward(q_deg)

    worst = {
        "environment": 0.0,
        "internal": 0.0,
        "object_nonpad": 0.0
    }

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        dist = float(c.dist) * 1000

        ar = a in robot_geoms
        br = b in robot_geoms
        ao = a in object_geoms
        bo = b in object_geoms

        if (
            (ar and b in environment_geoms)
            or (br and a in environment_geoms)
        ):
            worst["environment"] = min(
                worst["environment"],
                dist
            )

        elif ar and br:

            worst["internal"] = min(
                worst["internal"],
                dist
            )

        elif (
            (ar and bo)
            or (br and ao)
        ):

            robot_geom = a if ar else b

            if robot_geom not in tip_geoms:
                worst["object_nonpad"] = min(
                    worst["object_nonpad"],
                    dist
                )

    gaps = tip_gaps()

    fixed_gap = min(
        gaps[geom_name(i)]
        for i in fixed_tips
    )

    moving_gap = min(
        gaps[geom_name(i)]
        for i in moving_tips
    )

    all_tip_gap = min(gaps.values())

    joint_ok = bool(
        np.all(
            np.deg2rad(q_deg) >= limits[:, 0] - 1e-8
        )
        and np.all(
            np.deg2rad(q_deg) <= limits[:, 1] + 1e-8
        )
    )

    collision_ok = (
        worst["environment"] >= -0.05
        and worst["internal"] >= -0.05
        and worst["object_nonpad"] >= -0.05
    )

    pregrasp_ok = (
        joint_ok
        and collision_ok
        and all_tip_gap >= 3.0
        and all_tip_gap <= 30.0
    )

    return {
        "joint_ok": joint_ok,
        "collision_ok": collision_ok,
        "pregrasp_ok": pregrasp_ok,
        "worst_mm": worst,
        "fixed_gap_mm": float(fixed_gap),
        "moving_gap_mm": float(moving_gap),
        "all_tip_gap_mm": float(all_tip_gap),
        "tip_gaps_mm": gaps
    }

q_ref = np.asarray(
    repair["best"]["q_deg"],
    dtype=float
)

q_ref[5] = 45.0

forward(q_ref)

reference_position = d.site_xpos[site_id].copy()

reference_rotation = (
    d.site_xmat[site_id]
    .reshape(3, 3)
    .copy()
)

jacp = np.zeros((3, m.nv))
jacr = np.zeros((3, m.nv))

def solve_ik(target_position):

    q = q_ref.copy()

    for iteration in range(150):

        forward(q)

        position = d.site_xpos[site_id].copy()
        rotation = d.site_xmat[site_id].reshape(3, 3)

        position_error = target_position - position

        rotation_error = 0.5 * (
            np.cross(rotation[:, 0], reference_rotation[:, 0])
            + np.cross(rotation[:, 1], reference_rotation[:, 1])
            + np.cross(rotation[:, 2], reference_rotation[:, 2])
        )

        if (
            np.linalg.norm(position_error) < 0.0005
            and np.linalg.norm(rotation_error) < 0.02
        ):
            return q, True, iteration

        mujoco.mj_jacSite(
            m, d, jacp, jacr, site_id
        )

        J = np.vstack([
            jacp[:, dofids[:5]],
            jacr[:, dofids[:5]]
        ])

        error = np.concatenate([
            position_error,
            0.1 * rotation_error
        ])

        J_weighted = J.copy()
        J_weighted[3:] *= 0.1

        damping = 0.03

        dq = J_weighted.T @ np.linalg.solve(
            J_weighted @ J_weighted.T
            + damping**2 * np.eye(6),
            error
        )

        dq = np.clip(
            dq,
            -np.deg2rad(2.0),
            np.deg2rad(2.0)
        )

        q[:5] += np.rad2deg(dq)

        q[:5] = np.rad2deg(
            np.clip(
                np.deg2rad(q[:5]),
                limits[:5, 0],
                limits[:5, 1]
            )
        )

    return q, False, 150

directions = {
    "+X": np.array([1., 0., 0.]),
    "-X": np.array([-1., 0., 0.]),
    "+Y": np.array([0., 1., 0.]),
    "-Y": np.array([0., -1., 0.]),
    "+Z": np.array([0., 0., 1.]),
    "-Z": np.array([0., 0., -1.])
}

distances_mm = [5, 10, 15, 20, 30, 40]

results = []

print("=" * 76)
print("B392.11 CONTROLLED RETREAT IK SCREEN")
print("=" * 76)

print("REFERENCE_Q_DEG:", q_ref.tolist())
print("REFERENCE_SITE_XYZ:", reference_position.tolist())

for direction_name, local_direction in directions.items():

    world_direction = (
        reference_rotation @ local_direction
    )

    for distance_mm in distances_mm:

        target_position = (
            reference_position
            + world_direction * distance_mm / 1000.0
        )

        q, ik_ok, iterations = solve_ik(
            target_position
        )

        check = collision_check(q)

        forward(q)

        achieved_position = d.site_xpos[site_id].copy()

        position_error_mm = (
            np.linalg.norm(
                achieved_position - target_position
            ) * 1000
        )

        result = {
            "direction": direction_name,
            "distance_mm": distance_mm,
            "ik_ok": bool(ik_ok),
            "iterations": iterations,
            "position_error_mm": float(position_error_mm),
            "q_deg": q.tolist(),
            "check": check,
            "accepted": bool(
                ik_ok
                and position_error_mm <= 0.5
                and check["pregrasp_ok"]
            )
        }

        results.append(result)

        print(
            f"DIRECTION={direction_name:2s} "
            f"DIST={distance_mm:2d}mm "
            f"IK={str(ik_ok):5s} "
            f"ERR={position_error_mm:7.3f}mm "
            f"ENV={check['worst_mm']['environment']:8.3f} "
            f"TIP={check['all_tip_gap_mm']:8.3f} "
            f"PASS={result['accepted']}"
        )

accepted = [
    r for r in results
    if r["accepted"]
]

accepted.sort(
    key=lambda r: (
        r["distance_mm"],
        r["position_error_mm"]
    )
)

output = OUT / "B392_11_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.11",
        "reference_q_deg": q_ref.tolist(),
        "reference_site_xyz": reference_position.tolist(),
        "tested": len(results),
        "accepted_count": len(accepted),
        "best": accepted[0] if accepted else None,
        "results": results,
        "path_verified": False,
        "dynamic_grasp_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("TESTED:", len(results))
print("IK_CONVERGED:", sum(r["ik_ok"] for r in results))
print("ACCEPTED:", len(accepted))

if accepted:
    best = accepted[0]

    print("BEST_DIRECTION:", best["direction"])
    print("BEST_DISTANCE_MM:", best["distance_mm"])
    print("BEST_Q_DEG:", best["q_deg"])
    print("BEST_TIP_GAP_MM:", best["check"]["all_tip_gap_mm"])
else:
    print("BEST_DIRECTION: NONE")
    print(
        "NEXT_ACTION: STOP_LOCAL_RETREAT_AND_REPLAN_TOP_DOWN"
    )

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.11 COMPLETE")
