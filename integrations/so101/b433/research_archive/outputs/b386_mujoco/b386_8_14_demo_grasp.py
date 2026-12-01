import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

SOURCE = (
    OUT
    / "b386_8_13_pose_search_v2_20261108_211730_129665.json"
)

assert SCENE.is_file(), "SCENE_NOT_FOUND"
assert SOURCE.is_file(), "POSE_SEARCH_REPORT_NOT_FOUND"

with SOURCE.open(encoding="utf-8") as f:
    source_report = json.load(f)

candidate = source_report["best_combined"]

assert candidate["episode"] == 32
assert candidate["sample_index"] == 11676

START_Q = np.asarray(
    candidate["mujoco_q_rad"], dtype=float
)

assert START_Q.shape == (6,)
assert np.isfinite(START_Q).all()

print("========== B386.8.14 DEMO PHYSICAL GRASP ==========")

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def idx(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, f"NOT_FOUND: {name}"
    return int(i)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, int(i)
        ) or f"geom_{i}"
    )

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    idx(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joint_names
]

qids = np.array(
    [int(m.jnt_qposadr[j]) for j in jids]
)

aids = np.array([
    idx(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in joint_names
])

fixed_names = [
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
]

moving_names = [
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
]

fixed = {
    idx(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in fixed_names
}

moving = {
    idx(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in moving_names
}

object_joint = idx(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert m.jnt_type[object_joint] == mujoco.mjtJoint.mjJNT_FREE

object_body = int(m.jnt_bodyid[object_joint])
oq = int(m.jnt_qposadr[object_joint])
ov = int(m.jnt_dofadr[object_joint])

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

assert object_geoms

original_contype = m.geom_contype.copy()
original_conaffinity = m.geom_conaffinity.copy()

assert m.opt.gravity[2] < 0

# --------------------------------------------------
# 1. 指尖几何
# --------------------------------------------------

def tip_state():
    f = np.array([
        d.geom_xpos[i].copy()
        for i in fixed
    ]).mean(axis=0)

    a = np.array([
        d.geom_xpos[i].copy()
        for i in moving
    ]).mean(axis=0)

    return (
        (f + a) / 2,
        float(np.linalg.norm(f - a))
    )

def object_contacts():
    names = set()
    fixed_contact = False
    moving_contact = False

    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)

        if g1 not in object_geoms and g2 not in object_geoms:
            continue

        other = g2 if g1 in object_geoms else g1

        names.add(geom_name(other))

        if other in fixed:
            fixed_contact = True

        if other in moving:
            moving_contact = True

    return names, fixed_contact, moving_contact

# --------------------------------------------------
# 2. 从真实示教姿态初始化
# --------------------------------------------------

mujoco.mj_resetData(m, d)

d.qpos[qids] = START_Q
d.qvel[:] = 0
d.ctrl[aids] = START_Q

mujoco.mj_forward(m, d)

initial_tip, initial_gap = tip_state()

target = np.asarray(
    source_report["target_xyz"], dtype=float
)

initial_error = float(
    np.linalg.norm(initial_tip - target)
)

print("\n===== 1. DEMONSTRATION POSE =====")
print("EPISODE:", candidate["episode"])
print("SAMPLE_INDEX:", candidate["sample_index"])
print("TRAIN_STATE:", candidate["state"])
print("MUJOCO_Q_RAD:", START_Q.tolist())
print("TIP_XYZ:", initial_tip.tolist())
print("TARGET_XYZ:", target.tolist())
print("TIP_ERROR_M:", initial_error)
print("INITIAL_GAP_M:", initial_gap)

assert initial_error < 0.01, "DEMO_POSE_ALIGNMENT_FAILED"

# 方块自由放置在目标位置
d.qpos[oq:oq+3] = [
    target[0], target[1], 0.125
]
d.qpos[oq+3:oq+7] = [1, 0, 0, 0]
d.qvel[ov:ov+6] = 0

mujoco.mj_forward(m, d)

placed = d.xpos[object_body].copy()

initial_contact_names, _, _ = object_contacts()

print("\n===== 2. INITIAL CONTACT =====")
print("PLACED_OBJECT_XYZ:", placed.tolist())
print("INITIAL_CONTACT_GEOMS:", sorted(initial_contact_names))

# 自然沉降，允许正常接触，但不改变物理参数。
for _ in range(100):
    mujoco.mj_step(m, d)

settled = d.xpos[object_body].copy()
settled_contacts, _, _ = object_contacts()

print("SETTLED_OBJECT_XYZ:", settled.tolist())
print("SETTLED_CONTACT_GEOMS:", sorted(settled_contacts))

settling_xy_drift = float(
    np.linalg.norm(settled[:2] - placed[:2])
)

print("SETTLING_XY_DRIFT_M:", settling_xy_drift)

# 如果沉降时物体被推走，本轮不能认定是有效对位。
initialization_valid = bool(
    0.11 < settled[2] < 0.14
    and settling_xy_drift < 0.01
)

print("INITIALIZATION_VALID:", initialization_valid)

# --------------------------------------------------
# 3. 逐物理步监测
# --------------------------------------------------

stats = {
    "steps": 0,
    "fixed_steps": 0,
    "moving_steps": 0,
    "dual_steps": 0,
    "longest_dual_run": 0,
    "current_dual_run": 0,
    "hold_dual_steps": 0,
    "lifted_dual_steps": 0,
    "max_object_z": float(settled[2]),
    "contact_geoms": {},
}

trace = []

def physics(n, phase):
    for _ in range(n):
        mujoco.mj_step(m, d)

        stats["steps"] += 1

        names, fc, mc = object_contacts()
        dual = bool(fc and mc)

        for gname in names:
            stats["contact_geoms"][gname] = (
                stats["contact_geoms"].get(gname, 0) + 1
            )

        stats["fixed_steps"] += int(fc)
        stats["moving_steps"] += int(mc)
        stats["dual_steps"] += int(dual)

        stats["current_dual_run"] = (
            stats["current_dual_run"] + 1
            if dual else 0
        )

        stats["longest_dual_run"] = max(
            stats["longest_dual_run"],
            stats["current_dual_run"]
        )

        obj = d.xpos[object_body].copy()
        center, gap = tip_state()

        stats["max_object_z"] = max(
            stats["max_object_z"], float(obj[2])
        )

        if phase == "hold" and dual:
            stats["hold_dual_steps"] += 1

        if (
            phase == "lift"
            and dual
            and obj[2] > settled[2] + 0.02
        ):
            stats["lifted_dual_steps"] += 1

        trace.append({
            "phase": phase,
            "object_z": float(obj[2]),
            "tip_z": float(center[2]),
            "gap_m": gap,
            "dual": dual,
        })

# --------------------------------------------------
# 4. 闭合夹爪
# --------------------------------------------------

print("\n===== 3. CLOSURE =====")

start_grip = float(START_Q[5])
close_target = -0.10

# 初始朝关闭方向运动
for k, angle in enumerate(
    np.linspace(start_grip, close_target, 35), 1
):
    d.ctrl[aids[5]] = float(angle)

    physics(20, "closure")

    if k % 7 == 0:
        _, gap = tip_state()
        print(
            "CLOSURE_STEP:", k,
            "TARGET:", round(float(angle), 4),
            "ACTUAL:", round(float(d.qpos[qids[5]]), 4),
            "GAP_M:", round(gap, 5),
            "DUAL_STEPS:", stats["dual_steps"]
        )

# --------------------------------------------------
# 5. 保持夹持
# --------------------------------------------------

print("\n===== 4. GRIP HOLD =====")

physics(200, "hold")

hold_obj = d.xpos[object_body].copy()
hold_tip, _ = tip_state()

print("HOLD_OBJECT_XYZ:", hold_obj.tolist())
print("HOLD_TIP_XYZ:", hold_tip.tolist())
print("HOLD_DUAL_STEPS:", stats["hold_dual_steps"])

# --------------------------------------------------
# 6. 抬升逆运动学
# --------------------------------------------------

def solve_ik(target_xyz, q_start):
    saved = d.qpos.copy()

    q = np.asarray(q_start, dtype=float).copy()

    try:
        for _ in range(120):
            d.qpos[qids[:5]] = q
            mujoco.mj_forward(m, d)

            center, _ = tip_state()
            error = target_xyz - center

            if np.linalg.norm(error) < 0.003:
                break

            jac = np.zeros((3, 5))

            for j in range(5):
                d.qpos[qids[j]] = q[j] + 1e-4
                mujoco.mj_forward(m, d)

                plus, _ = tip_state()
                jac[:, j] = (plus - center) / 1e-4

                d.qpos[qids[j]] = q[j]

            damp = 0.03

            dq = jac.T @ np.linalg.solve(
                jac @ jac.T + damp**2 * np.eye(3),
                error
            )

            q += np.clip(dq, -0.04, 0.04)

            for j in range(5):
                if m.jnt_limited[jids[j]]:
                    lo, hi = m.jnt_range[jids[j]]
                    q[j] = np.clip(q[j], lo, hi)

    finally:
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)

    return q

# --------------------------------------------------
# 7. 物理抬升
# --------------------------------------------------

print("\n===== 5. LIFT =====")

lift_start, _ = tip_state()
lift_arm_q = d.qpos[qids[:5]].copy()

for k in range(1, 13):
    goal = lift_start.copy()
    goal[2] += 0.08 * k / 12

    goal_q = solve_ik(goal, lift_arm_q)

    d.ctrl[aids[:5]] = goal_q
    d.ctrl[aids[5]] = close_target

    physics(30, "lift")

    if k % 3 == 0:
        pos = d.xpos[object_body].copy()
        print(
            "LIFT_STEP:", k,
            "OBJECT_Z:", round(float(pos[2]), 5),
            "DUAL_STEPS:", stats["dual_steps"]
        )

# --------------------------------------------------
# 8. 最终报告
# --------------------------------------------------

final_obj = d.xpos[object_body].copy()

lift_m = float(
    stats["max_object_z"] - settled[2]
)

final_lift_m = float(
    final_obj[2] - settled[2]
)

# 严格条件：对位有效、持续夹持、抬升期间
# 维持双侧接触，最终物体仍高于初始位置。
success = bool(
    initialization_valid
    and stats["hold_dual_steps"] >= 10
    and stats["longest_dual_run"] >= 10
    and stats["lifted_dual_steps"] >= 10
    and lift_m >= 0.02
    and final_lift_m >= 0.015
)

assert np.array_equal(
    original_contype, m.geom_contype
)

assert np.array_equal(
    original_conaffinity, m.geom_conaffinity
)

print("\n========== B386.8.14 FINAL REPORT ==========")
print("SOURCE_EPISODE:", candidate["episode"])
print("SOURCE_SAMPLE_INDEX:", candidate["sample_index"])
print("INITIAL_TIP_ERROR_M:", initial_error)
print("INITIALIZATION_VALID:", initialization_valid)
print("INITIAL_CONTACT_GEOMS:", sorted(initial_contact_names))
print("SETTLING_XY_DRIFT_M:", settling_xy_drift)
print("FIXED_CONTACT_STEPS:", stats["fixed_steps"])
print("MOVING_CONTACT_STEPS:", stats["moving_steps"])
print("DUAL_CONTACT_STEPS:", stats["dual_steps"])
print("LONGEST_DUAL_RUN:", stats["longest_dual_run"])
print("HOLD_DUAL_STEPS:", stats["hold_dual_steps"])
print("LIFTED_DUAL_STEPS:", stats["lifted_dual_steps"])
print("MAX_LIFT_HEIGHT_M:", lift_m)
print("FINAL_LIFT_HEIGHT_M:", final_lift_m)
print("FINAL_OBJECT_XYZ:", final_obj.tolist())
print("CONTACT_GEOMS:", stats["contact_geoms"])
print("PHYSICAL_GRASP_LIFT_SUCCESS:", success)

report = {
    "stage": "B386.8.14",
    "source": "ACT70_candidate_episode32",
    "episode": int(candidate["episode"]),
    "sample_index": int(candidate["sample_index"]),
    "start_q_rad": START_Q.tolist(),
    "initial_tip_error_m": initial_error,
    "initial_contact_geoms": sorted(initial_contact_names),
    "settling_xy_drift_m": settling_xy_drift,
    "initialization_valid": initialization_valid,
    "initial_object_xyz": settled.tolist(),
    "final_object_xyz": final_obj.tolist(),
    "max_lift_height_m": lift_m,
    "final_lift_height_m": final_lift_m,
    "stats": stats,
    "trace": trace,
    "physical_grasp_lift_success": success,
    "act_autonomous_success_verified": False,
    "ppo_improvement_verified": False,
    "simulation_only": True
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
path = OUT / f"b386_8_14_demo_grasp_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("\nREPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("GRAVITY_ENABLED: YES")
print("COLLISION_MASKS_UNCHANGED: YES")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("HARDWARE_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

if success:
    print("\nB386_8_14_DEMO_GRASP_PASS")
else:
    print("\nB386_8_14_DEMO_GRASP_NOT_YET_VERIFIED")

print("\nB386_8_14_COMPLETE")
