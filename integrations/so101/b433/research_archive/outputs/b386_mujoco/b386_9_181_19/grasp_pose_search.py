import os
import json
import hashlib
import itertools
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_19"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

IK_FILE = ROOT / "b386_9_181_15/grasp_reachability_report.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

ik = json.loads(IK_FILE.read_text(encoding="utf-8"))
assert ik["scene_sha256"] == EXPECTED

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert (m.ngeom, m.nu) == (61, 6)

J = mujoco.mjtObj.mjOBJ_JOINT
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY
S = mujoco.mjtObj.mjOBJ_SITE

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def gname(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

arm_names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

arm_jids = [ident(J, n) for n in arm_names]
qids = [int(m.jnt_qposadr[j]) for j in arm_jids]
vids = [int(m.jnt_dofadr[j]) for j in arm_jids]

gripper_jid = ident(J, "gripper")
gripper_qid = int(m.jnt_qposadr[gripper_jid])

obj_bid = ident(B, "b386_object")
obj_gid = ident(G, "b386_object_geom")
tip_sid = ident(S, "gripperframe")

free_jid = int(m.body_jntadr[obj_bid])
assert m.jnt_type[free_jid] == mujoco.mjtJoint.mjJNT_FREE
free_qid = int(m.jnt_qposadr[free_jid])

fixed = [
    i for i in range(m.ngeom)
    if gname(i).startswith("fixed_jaw_")
]

moving = [
    i for i in range(m.ngeom)
    if gname(i).startswith("moving_jaw_")
]

assert fixed and moving

approach_q = np.asarray(
    ik["results"]["APPROACH"]["joint_positions_rad"],
    dtype=float,
)

assert approach_q.shape == (5,)

mujoco.mj_resetData(m, d)

# Only set MuJoCo simulation state.
d.qpos[free_qid:free_qid+3] = [0.32, 0.0, 0.053]
d.qpos[free_qid+3:free_qid+7] = [1, 0, 0, 0]

d.qpos[qids] = approach_q

joint_limits = np.asarray(
    [m.jnt_range[j] for j in arm_jids],
    dtype=float,
)

assert np.all(joint_limits[:, 1] > joint_limits[:, 0])

gripper_low = float(m.jnt_range[gripper_jid, 0])
gripper_high = float(m.jnt_range[gripper_jid, 1])

mujoco.mj_forward(m, d)

base_site = d.site_xpos[tip_sid].copy()

def set_q(q):
    d.qpos[qids] = q
    mujoco.mj_forward(m, d)

def solve_position(target):
    q = approach_q.copy()
    best_q = q.copy()
    best_err = float("inf")

    for iteration in range(70):
        set_q(q)

        error = target - d.site_xpos[tip_sid]
        err = float(np.linalg.norm(error))

        if err < best_err:
            best_err = err
            best_q = q.copy()

        if err < 0.001:
            break

        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))

        mujoco.mj_jacSite(
            m, d, jp, jr, tip_sid
        )

        jac = jp[:, vids]

        damping = 0.02

        dq = jac.T @ np.linalg.solve(
            jac @ jac.T
            + damping**2 * np.eye(3),
            error,
        )

        dq = np.clip(dq, -0.08, 0.08)

        q = np.clip(
            q + dq,
            joint_limits[:, 0],
            joint_limits[:, 1],
        )

    set_q(best_q)

    return best_q, best_err

def distance_to_object(gids):
    candidates = []

    for gid in gids:
        nearest = np.zeros(6)

        dist = float(
            mujoco.mj_geomDistance(
                m, d, obj_gid, gid, 1.0, nearest
            )
        )

        assert np.isfinite(dist)

        candidates.append({
            "geom": gname(gid),
            "distance_mm": dist * 1000,
            "nearest_points_xyz": nearest.tolist(),
        })

    return min(
        candidates,
        key=lambda x: x["distance_mm"]
    )

def robot_bin_penetration():
    maximum = 0.0

    for k in range(d.ncon):
        c = d.contact[k]

        if c.dist >= 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        for bg, other in ((a, b), (b, a)):
            if not gname(bg).startswith(
                "b386_visual_bin"
            ):
                continue

            # Object-bin contact is not robot-bin collision.
            if other == obj_gid:
                continue

            if int(m.geom_bodyid[other]) == 0:
                continue

            maximum = max(
                maximum,
                -float(c.dist) * 1000,
            )

    return maximum

offset_x = [-0.015, 0.0, 0.015]
offset_y = [-0.020, -0.010, 0.0, 0.010, 0.020]
offset_z = [-0.020, -0.010, 0.0, 0.010, 0.020]

gripper_angles = [
    gripper_low,
    min(gripper_low + 0.08, gripper_high),
    min(gripper_low + 0.16, gripper_high),
]

results = []

print("========== B386.9.181.19 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("BASE_GRIPPERFRAME:", base_site.tolist())
print("CANDIDATE_POSITIONS:", 75)
print("GRIPPER_ANGLES:", gripper_angles)

for dx, dy, dz in itertools.product(
    offset_x, offset_y, offset_z
):
    desired = base_site + np.array([
        dx, dy, dz
    ])

    q, error = solve_position(desired)

    for gripper_angle in gripper_angles:
        d.qpos[gripper_qid] = gripper_angle
        mujoco.mj_forward(m, d)

        f = distance_to_object(fixed)
        mv = distance_to_object(moving)

        robot_bin_pen = robot_bin_penetration()

        fd = f["distance_mm"]
        md = mv["distance_mm"]

        # Prefer small, nonpenetrating jaw gaps.
        # Penetration is penalized rather than treated as success.
        jaw_score = (
            abs(fd - 1.0)
            + abs(md - 1.0)
        )

        penetration_penalty = (
            10.0 * max(0.0, -fd)
            + 10.0 * max(0.0, -md)
        )

        safety_penalty = (
            100.0 * robot_bin_pen
        )

        score = (
            jaw_score
            + penetration_penalty
            + safety_penalty
            + 10.0 * error * 1000
        )

        record = {
            "offset_mm": [
                dx * 1000,
                dy * 1000,
                dz * 1000,
            ],
            "gripper_angle_rad": float(
                gripper_angle
            ),
            "arm_joints_rad": q.tolist(),
            "gripperframe_xyz": (
                d.site_xpos[tip_sid].tolist()
            ),
            "ik_error_mm": error * 1000,
            "fixed_distance_mm": fd,
            "moving_distance_mm": md,
            "fixed_nearest": f,
            "moving_nearest": mv,
            "robot_bin_penetration_mm": (
                robot_bin_pen
            ),
            "score": float(score),
            "static_candidate_only": True,
        }

        results.append(record)

results.sort(key=lambda x: x["score"])

best = results[0]

print("\n========== TOP 10 CANDIDATES ==========")

for rank, item in enumerate(
    results[:10], start=1
):
    print(
        f"RANK={rank:02d}",
        f"OFFSET_MM={item['offset_mm']}",
        f"GRIPPER_RAD={item['gripper_angle_rad']:.4f}",
        f"FIXED_MM={item['fixed_distance_mm']:.3f}",
        f"MOVING_MM={item['moving_distance_mm']:.3f}",
        f"IK_ERROR_MM={item['ik_error_mm']:.3f}",
        f"ROBOT_BIN_PEN_MM="
        f"{item['robot_bin_penetration_mm']:.3f}",
        f"SCORE={item['score']:.3f}",
    )

report = {
    "stage": "B386.9.181.19",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED,
    "method": "Static IK offset grid search",
    "candidate_count": len(results),
    "baseline_approach_xyz": base_site.tolist(),
    "best_candidate": best,
    "top_10": results[:10],
    "all_candidates": results,
    "jaw_contacts_physically_verified": False,
    "dynamic_grasp_verified": False,
    "gripper_orientation_optimized": False,
    "full_self_collision_verified": False,
    "trajectory_collision_free_verified": False,
    "mj_step_executed": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "grasp_pose_search_report.json"

path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("STATIC_SEARCH_COMPLETED:", len(results))
print("BEST_OFFSET_MM:", best["offset_mm"])
print(
    "BEST_FIXED_DISTANCE_MM:",
    round(best["fixed_distance_mm"], 3)
)
print(
    "BEST_MOVING_DISTANCE_MM:",
    round(best["moving_distance_mm"], 3)
)
print(
    "BEST_ROBOT_BIN_PEN_MM:",
    round(best["robot_bin_penetration_mm"], 3)
)
print("ACTUAL_DUAL_CONTACT_VERIFIED: NO")
print("DYNAMIC_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("MJ_STEP_EXECUTED: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_19_COMPLETE")
