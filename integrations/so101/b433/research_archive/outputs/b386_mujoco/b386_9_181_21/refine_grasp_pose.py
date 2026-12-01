import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_21"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SEARCH = ROOT / "b386_9_181_19/grasp_pose_search_report.json"
PREVIOUS = ROOT / "b386_9_181_20/safe_candidate_validation.json"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

search = json.loads(SEARCH.read_text(encoding="utf-8"))
previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))

assert search["scene_sha256"] == EXPECTED
assert previous["scene_sha256"] == EXPECTED

best_old = search["best_candidate"]
safe_old = previous["selected"]

assert safe_old is not None

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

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
arm_qids = [int(m.jnt_qposadr[j]) for j in arm_jids]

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

limits = np.array(
    [m.jnt_range[j] for j in arm_jids]
)

grip_limits = m.jnt_range[gripper_jid]

q_best = np.array(
    best_old["arm_joints_rad"], dtype=float
)
q_safe = np.array(
    safe_old["arm_joints_rad"], dtype=float
)

grip_best = float(best_old["gripper_angle_rad"])
grip_safe = float(safe_old["gripper_angle_rad"])

mujoco.mj_resetData(m, d)

d.qpos[free_qid:free_qid+3] = [0.32, 0.0, 0.053]
d.qpos[free_qid+3:free_qid+7] = [1, 0, 0, 0]

def nearest(gids):
    best = None

    for gid in gids:
        points = np.zeros(6)

        distance = float(
            mujoco.mj_geomDistance(
                m, d, obj_gid, gid, 1.0, points
            )
        )

        if not np.isfinite(distance):
            raise RuntimeError("NONFINITE_GEOMETRY_DISTANCE")

        if best is None or distance < best["distance_m"]:
            best = {
                "geom": gname(gid),
                "distance_m": distance,
                "distance_mm": distance * 1000,
            }

    return best

def robot_bin_penetration():
    maximum = 0.0

    for k in range(d.ncon):
        c = d.contact[k]

        if not np.isfinite(c.dist):
            raise RuntimeError("NONFINITE_CONTACT")

        if c.dist >= 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        for bg, other in ((a, b), (b, a)):
            if not gname(bg).startswith("b386_visual_bin"):
                continue

            if other == obj_gid:
                continue

            if int(m.geom_bodyid[other]) == 0:
                continue

            maximum = max(
                maximum,
                -float(c.dist) * 1000
            )

    return maximum

def evaluate(q, grip):
    q = np.asarray(q, dtype=float)

    if not np.isfinite(q).all():
        return None

    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        return None

    if not grip_limits[0] <= grip <= grip_limits[1]:
        return None

    d.qpos[arm_qids] = q
    d.qpos[gripper_qid] = grip

    mujoco.mj_forward(m, d)

    f = nearest(fixed)
    mv = nearest(moving)
    rb = robot_bin_penetration()

    fd = f["distance_mm"]
    md = mv["distance_mm"]

    valid = (
        fd >= 0.2
        and md >= 0.2
        and rb <= 0.01
    )

    score = (
        max(fd, md)
        + 0.1 * (fd + md)
    )

    return {
        "arm_joints_rad": q.tolist(),
        "gripper_angle_rad": float(grip),
        "gripperframe_xyz": d.site_xpos[tip_sid].tolist(),
        "fixed_distance_mm": fd,
        "moving_distance_mm": md,
        "fixed_geom": f["geom"],
        "moving_geom": mv["geom"],
        "robot_bin_penetration_mm": rb,
        "nonpenetrating": bool(valid),
        "score": float(score),
    }

rng = np.random.default_rng(38618121)

results = []
valid = []

def test(q, grip):
    r = evaluate(q, grip)

    if r is None:
        return

    results.append(r)

    if r["nonpenetrating"]:
        valid.append(r)

# 第一部分：连接已知候选位姿。
for alpha in np.linspace(0, 1, 81):
    q = (1-alpha)*q_best + alpha*q_safe
    grip = (1-alpha)*grip_best + alpha*grip_safe

    test(q, grip)

# 第二部分：围绕原先最接近物体的位姿精细搜索。
for i in range(3000):
    if i % 3 == 0:
        center = q_best
        grip_center = grip_best
    elif i % 3 == 1:
        center = (q_best + q_safe) / 2
        grip_center = (grip_best + grip_safe) / 2
    else:
        alpha = rng.uniform(0, 1)
        center = (1-alpha)*q_best + alpha*q_safe
        grip_center = (1-alpha)*grip_best + alpha*grip_safe

    scale = (0.005, 0.015, 0.030)[i % 3]

    q = center + rng.normal(
        0, scale, size=5
    )

    grip = float(
        grip_center + rng.normal(0, 0.025)
    )

    test(q, grip)

valid.sort(key=lambda x: x["score"])

near_dual = [
    x for x in valid
    if (
        x["fixed_distance_mm"] <= 2.0
        and x["moving_distance_mm"] <= 2.0
    )
]

print("========== B386.9.181.21 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("EVALUATED:", len(results))
print("NONPENETRATING:", len(valid))
print("BOTH_JAWS_WITHIN_2MM:", len(near_dual))

print("\n========== TOP 10 ==========")

for rank, r in enumerate(valid[:10], 1):
    print(
        f"RANK={rank:02d}",
        f"FIXED_MM={r['fixed_distance_mm']:.3f}",
        f"MOVING_MM={r['moving_distance_mm']:.3f}",
        f"ROBOT_BIN_PEN_MM="
        f"{r['robot_bin_penetration_mm']:.3f}",
        f"GRIPPER_RAD={r['gripper_angle_rad']:.4f}",
    )

best = valid[0] if valid else None

report = {
    "stage": "B386.9.181.21",
    "scene_sha256": EXPECTED,
    "mujoco_version": mujoco.__version__,
    "method": "Deterministic local joint-space search",
    "evaluated_candidates": len(results),
    "nonpenetrating_candidates": len(valid),
    "both_jaws_within_2mm_count": len(near_dual),
    "best_nonpenetrating": best,
    "top_10": valid[:10],
    "near_dual_candidates": near_dual[:20],
    "actual_dual_contact_verified": False,
    "dynamic_grasp_verified": False,
    "complete_self_collision_verified": False,
    "trajectory_safety_verified": False,
    "mj_step_executed": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "refined_grasp_pose_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("NONPENETRATING_CANDIDATES:", len(valid))
print("BOTH_JAWS_WITHIN_2MM:", len(near_dual))

if best:
    print(
        "BEST_FIXED_DISTANCE_MM:",
        round(best["fixed_distance_mm"], 3)
    )
    print(
        "BEST_MOVING_DISTANCE_MM:",
        round(best["moving_distance_mm"], 3)
    )

print("STATIC_GEOMETRY_SEARCH: COMPLETE")
print("DYNAMIC_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("MJ_STEP_EXECUTED: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_21_COMPLETE")
