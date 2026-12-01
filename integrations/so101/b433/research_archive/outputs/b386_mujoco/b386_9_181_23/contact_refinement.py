import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_23"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)
SOURCE = ROOT / "b386_9_181_21/refined_grasp_pose_report.json"

HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == HASH

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

source = json.loads(SOURCE.read_text())
assert source["scene_sha256"] == HASH
base = source["best_nonpenetrating"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
A = mujoco.mjtObj.mjOBJ_ACTUATOR
B = mujoco.mjtObj.mjOBJ_BODY
G = mujoco.mjtObj.mjOBJ_GEOM

def get(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def name(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

jids = [get(J, n) for n in names]
aids = [get(A, n) for n in names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

obj_body = get(B, "b386_object")
obj_geom = get(G, "b386_object_geom")

free_j = int(m.body_jntadr[obj_body])
assert m.jnt_type[free_j] == mujoco.mjtJoint.mjJNT_FREE
free_q = int(m.jnt_qposadr[free_j])

fixed = {
    i for i in range(m.ngeom)
    if name(i).startswith("fixed_jaw_")
}
moving = {
    i for i in range(m.ngeom)
    if name(i).startswith("moving_jaw_")
}
assert fixed and moving

limits = np.array([
    m.actuator_ctrlrange[a] for a in aids[:5]
])

gripper_low = float(m.actuator_ctrlrange[aids[5], 0])
base_q = np.asarray(base["arm_joints_rad"], dtype=float)

def reset(q, grip):
    mujoco.mj_resetData(m, d)
    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]
    d.qpos[qids[:5]] = q
    d.qpos[qids[5]] = grip

    for i, aid in enumerate(aids):
        lo, hi = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(d.qpos[qids[i]], lo, hi)

    mujoco.mj_forward(m, d)

def gap(ids):
    return min(
        float(mujoco.mj_geomDistance(
            m, d, obj_geom, gid, 1.0, np.zeros(6)
        )) * 1000
        for gid in ids
    )

def robot_bin_pen():
    maximum = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist >= 0:
            continue
        a, b = int(c.geom1), int(c.geom2)
        for x, y in ((a, b), (b, a)):
            if (
                name(x).startswith("b386_visual_bin")
                and y != obj_geom
                and int(m.geom_bodyid[y]) != 0
            ):
                maximum = max(maximum, -float(c.dist) * 1000)
    return maximum

def contact_flags():
    f = mv = False
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist > 0:
            continue
        a, b = int(c.geom1), int(c.geom2)
        if obj_geom in (a, b):
            other = b if a == obj_geom else a
            f |= other in fixed
            mv |= other in moving
    return f, mv

rng = np.random.default_rng(38618123)
candidates = []

print("========== B386.9.181.23 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("BASE_FIXED_MM:", base["fixed_distance_mm"])
print("BASE_MOVING_MM:", base["moving_distance_mm"])

# 仅在原最佳位姿附近搜索，不改变模型。
for i in range(5000):
    if i == 0:
        q = base_q.copy()
    else:
        scale = [0.002, 0.005, 0.01][i % 3]
        q = base_q + rng.normal(0, scale, 5)

    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        continue

    reset(q, gripper_low)
    fg = gap(fixed)
    mg = gap(moving)
    bp = robot_bin_pen()

    # 允许极小接触重叠，禁止明显的静态穿透。
    if (
        -0.2 <= fg <= 0.5
        and -0.2 <= mg <= 0.5
        and bp <= 0.01
    ):
        candidates.append({
            "q": q.tolist(),
            "gripper": gripper_low,
            "fixed_gap_mm": fg,
            "moving_gap_mm": mg,
            "robot_bin_pen_mm": bp,
            "score": abs(fg) + abs(mg),
        })

candidates.sort(key=lambda x: x["score"])
print("NEAR_CONTACT_CANDIDATES:", len(candidates))

report = {
    "stage": "B386.9.181.23",
    "scene_sha256": HASH,
    "static_candidates": len(candidates),
    "selected": candidates[0] if candidates else None,
    "physical_steps": 0,
    "fixed_contact_seen": False,
    "moving_contact_seen": False,
    "dual_contact_seen": False,
    "stop_reason": None,
    "isolated_pose_test": True,
    "approach_trajectory_verified": False,
    "physical_grasp_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

if candidates:
    selected = candidates[0]
    reset(
        np.asarray(selected["q"], dtype=float),
        selected["gripper"]
    )

    print("SELECTED_FIXED_MM:", selected["fixed_gap_mm"])
    print("SELECTED_MOVING_MM:", selected["moving_gap_mm"])
    print("SELECTED_ARM_Q:", selected["q"])

    initial_obj = d.xpos[obj_body].copy()
    samples = []
    f_seen = mv_seen = dual_seen = False

    for step in range(150):
        mujoco.mj_step(m, d)

        if not (
            np.isfinite(d.qpos).all()
            and np.isfinite(d.qvel).all()
        ):
            report["stop_reason"] = "NONFINITE_STATE"
            break

        f, mv = contact_flags()
        f_seen |= f
        mv_seen |= mv
        dual_seen |= f and mv

        bp = robot_bin_pen()
        fg = gap(fixed)
        mg = gap(moving)

        samples.append({
            "step": step + 1,
            "fixed_contact": f,
            "moving_contact": mv,
            "dual_contact": f and mv,
            "fixed_gap_mm": fg,
            "moving_gap_mm": mg,
            "robot_bin_pen_mm": bp,
            "object_xyz": d.xpos[obj_body].tolist(),
        })

        if bp > 1.0:
            report["stop_reason"] = "ROBOT_BIN_PEN_GT_1MM"
            break

    report["physical_steps"] = len(samples)
    report["samples"] = samples
    report["fixed_contact_seen"] = f_seen
    report["moving_contact_seen"] = mv_seen
    report["dual_contact_seen"] = dual_seen
    report["object_displacement_mm"] = float(
        np.linalg.norm(d.xpos[obj_body] - initial_obj) * 1000
    )

    print("PHYSICAL_STEPS:", len(samples))
    print("FIXED_CONTACT_SEEN:", f_seen)
    print("MOVING_CONTACT_SEEN:", mv_seen)
    print("DUAL_CONTACT_SEEN:", dual_seen)
    print("OBJECT_DISPLACEMENT_MM:",
          report["object_displacement_mm"])
    print("STOP_REASON:", report["stop_reason"])
else:
    report["stop_reason"] = "NO_NEAR_CONTACT_CANDIDATE"

path = OUT / "contact_refinement_report.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == HASH

print("\n========== FINAL VERDICT ==========")
print("NEAR_CONTACT_CANDIDATES:", len(candidates))
print("DYNAMIC_DUAL_CONTACT:", report["dual_contact_seen"])
print("PHYSICAL_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_23_COMPLETE")
