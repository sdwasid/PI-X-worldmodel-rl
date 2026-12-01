import os
import json
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101/scene_b386_pick_place.xml"
)

OUT = Path("outputs/b386_mujoco")

assert SCENE.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def idx(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    if i < 0:
        raise RuntimeError(f"MODEL_NAME_NOT_FOUND: {name}")
    return int(i)

def name(kind, i):
    return mujoco.mj_id2name(m, kind, int(i)) or f"id_{i}"

print("========== B386.8.4 V2 GRASP VALIDATION ==========")

# ==================================================
# 1. 根据自由关节自动定位方块
# ==================================================

obj_joint = idx(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert m.jnt_type[obj_joint] == mujoco.mjtJoint.mjJNT_FREE

obj_body = int(m.jnt_bodyid[obj_joint])
obj_qadr = int(m.jnt_qposadr[obj_joint])
obj_vadr = int(m.jnt_dofadr[obj_joint])

obj_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == obj_body
    and int(m.geom_contype[i]) != 0
}

assert obj_geoms, "OBJECT_COLLISION_GEOM_NOT_FOUND"

print("\n===== OBJECT AUTO DETECTION =====")
print("OBJECT_BODY_ID:", obj_body)
print(
    "OBJECT_BODY_NAME:",
    name(mujoco.mjtObj.mjOBJ_BODY, obj_body),
)
print("OBJECT_GEOM_IDS:", sorted(obj_geoms))
print(
    "OBJECT_GEOM_NAMES:",
    [
        name(mujoco.mjtObj.mjOBJ_GEOM, i)
        for i in sorted(obj_geoms)
    ],
)

# ==================================================
# 2. 机械臂关节及控制器
# ==================================================

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    idx(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joints
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

aids = np.array([
    idx(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in joints
])

fixed = {
    idx(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in [
        "fixed_jaw_sph_tip1",
        "fixed_jaw_sph_tip2",
        "fixed_jaw_sph_tip3",
    ]
}

moving = {
    idx(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in [
        "moving_jaw_sph_tip1",
        "moving_jaw_sph_tip2",
        "moving_jaw_sph_tip3",
    ]
}

print("\n===== MODEL =====")
print("NQ:", m.nq)
print("NU:", m.nu)
print("GRAVITY:", m.opt.gravity.tolist())
print("JOINT_QPOS_IDS:", qids.tolist())

assert m.opt.gravity[2] < 0

contype_before = m.geom_contype.copy()
conaffinity_before = m.geom_conaffinity.copy()

# ==================================================
# 3. 指尖中心
# ==================================================

def tip_state():
    mujoco.mj_forward(m, d)

    f = np.array([
        d.geom_xpos[g].copy()
        for g in fixed
    ])

    a = np.array([
        d.geom_xpos[g].copy()
        for g in moving
    ])

    fc = f.mean(axis=0)
    ac = a.mean(axis=0)

    return (fc + ac) / 2, float(np.linalg.norm(fc - ac))

# ==================================================
# 4. 仿真逆运动学
# ==================================================

def solve_ik(target, q_start, grip_angle):
    old_state = d.qpos.copy()
    q = np.array(q_start, dtype=float).copy()

    try:
        for _ in range(160):
            d.qpos[qids[:5]] = q
            d.qpos[qids[5]] = grip_angle

            p, _ = tip_state()
            err = np.asarray(target) - p

            if np.linalg.norm(err) < 0.003:
                break

            jac = np.zeros((3, 5))

            for k in range(5):
                d.qpos[qids[k]] += 1e-4
                p2, _ = tip_state()
                jac[:, k] = (p2 - p) / 1e-4
                d.qpos[qids[k]] = q[k]

            damp = 0.03

            delta = jac.T @ np.linalg.solve(
                jac @ jac.T + damp**2 * np.eye(3),
                err,
            )

            q += np.clip(delta, -0.04, 0.04)

            for k in range(5):
                if m.jnt_limited[jids[k]]:
                    lo, hi = m.jnt_range[jids[k]]
                    q[k] = np.clip(q[k], lo, hi)

        d.qpos[qids[:5]] = q
        d.qpos[qids[5]] = grip_angle

        actual, _ = tip_state()
        error = float(np.linalg.norm(actual - target))

    finally:
        d.qpos[:] = old_state
        mujoco.mj_forward(m, d)

    return q, error

# ==================================================
# 5. 初始化抓取位置
# ==================================================

OPEN_RAD = 0.75
CLOSE_RAD = -0.10

mujoco.mj_resetData(m, d)

start_q = d.qpos[qids[:5]].copy()

target = np.array([0.30, 0.06, 0.12])

q, alignment_error = solve_ik(
    target,
    start_q,
    OPEN_RAD,
)

print("\n===== INITIAL ALIGNMENT =====")
print("IK_ERROR_M:", alignment_error)
print("TARGET_XYZ:", target.tolist())

if alignment_error > 0.02:
    print("WARNING: IK_ALIGNMENT_NOT_WITHIN_2CM")

d.qpos[qids[:5]] = q
d.qpos[qids[5]] = OPEN_RAD
d.qvel[:] = 0

d.ctrl[aids[:5]] = q
d.ctrl[aids[5]] = OPEN_RAD

mujoco.mj_forward(m, d)

center, gap = tip_state()

print("TIP_CENTER:", center.tolist())
print("INITIAL_TIP_GAP_M:", gap)

# 物体保持自由，落在桌面上
assert 0.12 < center[0] < 0.58
assert abs(center[1]) < 0.22

d.qpos[obj_qadr:obj_qadr+3] = [
    center[0],
    center[1],
    0.125,
]

d.qpos[obj_qadr+3:obj_qadr+7] = [
    1, 0, 0, 0
]

d.qvel[obj_vadr:obj_vadr+6] = 0

mujoco.mj_forward(m, d)

placed_xyz = d.xpos[obj_body].copy()

# 方块在真实重力和完整碰撞下沉降
for _ in range(100):
    mujoco.mj_step(m, d)

initial_xyz = d.xpos[obj_body].copy()

print("\n===== OBJECT INITIALIZATION =====")
print("PLACED_XYZ:", placed_xyz.tolist())
print("SETTLED_XYZ:", initial_xyz.tolist())
print(
    "SETTLING_XY_DRIFT_M:",
    float(np.linalg.norm(initial_xyz[:2] - placed_xyz[:2])),
)

assert 0.11 < initial_xyz[2] < 0.14, (
    "OBJECT_NOT_ON_TABLE"
)

# ==================================================
# 6. 逐物理步记录接触
# ==================================================

stats = {
    "steps": 0,
    "fixed_steps": 0,
    "moving_steps": 0,
    "dual_steps": 0,
    "longest_dual_run": 0,
    "current_dual_run": 0,
    "max_height": float(initial_xyz[2]),
    "contact_geoms": {},
}

trace = []

def physics(n, phase):
    for _ in range(n):
        mujoco.mj_step(m, d)

        stats["steps"] += 1

        f_contact = False
        a_contact = False
        other_robot_contact = False

        for k in range(d.ncon):
            c = d.contact[k]

            g1, g2 = int(c.geom1), int(c.geom2)

            if not (
                g1 in obj_geoms
                or g2 in obj_geoms
            ):
                continue

            other = g2 if g1 in obj_geoms else g1

            gname = name(
                mujoco.mjtObj.mjOBJ_GEOM,
                other,
            )

            stats["contact_geoms"][gname] = (
                stats["contact_geoms"].get(gname, 0) + 1
            )

            if other in fixed:
                f_contact = True

            if other in moving:
                a_contact = True

            if int(m.geom_bodyid[other]) not in (0, obj_body):
                other_robot_contact = True

        stats["fixed_steps"] += int(f_contact)
        stats["moving_steps"] += int(a_contact)

        dual = f_contact and a_contact
        stats["dual_steps"] += int(dual)

        stats["current_dual_run"] = (
            stats["current_dual_run"] + 1
            if dual else 0
        )

        stats["longest_dual_run"] = max(
            stats["longest_dual_run"],
            stats["current_dual_run"],
        )

        xyz = d.xpos[obj_body].copy()
        grip_xyz, tip_gap = tip_state()

        stats["max_height"] = max(
            stats["max_height"],
            float(xyz[2]),
        )

        trace.append({
            "phase": phase,
            "step": stats["steps"],
            "object_z": float(xyz[2]),
            "gripper_z": float(grip_xyz[2]),
            "tip_gap": tip_gap,
            "fixed": f_contact,
            "moving": a_contact,
            "dual": dual,
            "robot_contact": other_robot_contact,
        })

# ==================================================
# 7. 实际闭合
# ==================================================

print("\n===== PHASE 1: CLOSURE =====")

for k, angle in enumerate(
    np.linspace(OPEN_RAD, CLOSE_RAD, 35),
    1,
):
    d.ctrl[aids[5]] = float(angle)
    physics(20, "closure")

    if k % 5 == 0:
        _, current_gap = tip_state()

        print(
            "STEP:", k,
            "GRIPPER_TARGET:", round(float(angle), 4),
            "GRIPPER_ACTUAL:",
            round(float(d.qpos[qids[5]]), 4),
            "GAP_M:", round(current_gap, 5),
            "DUAL_STEPS:", stats["dual_steps"],
        )

# ==================================================
# 8. 保持夹持
# ==================================================

print("\n===== PHASE 2: HOLD =====")

physics(200, "hold")

print("DUAL_STEPS:", stats["dual_steps"])
print("LONGEST_DUAL_RUN:", stats["longest_dual_run"])
print("OBJECT_Z:", float(d.xpos[obj_body][2]))

# ==================================================
# 9. 抬升尝试
# ==================================================

print("\n===== PHASE 3: LIFT =====")

start_center, _ = tip_state()
start_arm = d.qpos[qids[:5]].copy()

for k in range(1, 13):
    goal = start_center.copy()
    goal[2] += 0.08 * k / 12

    q_goal, ik_err = solve_ik(
        goal,
        start_arm,
        float(d.qpos[qids[5]]),
    )

    d.ctrl[aids[:5]] = q_goal
    d.ctrl[aids[5]] = CLOSE_RAD

    physics(30, "lift")

    if k % 3 == 0:
        xyz = d.xpos[obj_body].copy()
        grip_xyz, _ = tip_state()

        print(
            "LIFT_STEP:", k,
            "OBJECT_Z:", round(float(xyz[2]), 5),
            "GRIPPER_Z:", round(float(grip_xyz[2]), 5),
            "IK_ERROR_M:", round(ik_err, 5),
        )

# ==================================================
# 10. 最终验收
# ==================================================

final_xyz = d.xpos[obj_body].copy()

stable_dual = stats["longest_dual_run"] >= 10

lift_height = (
    stats["max_height"] - float(initial_xyz[2])
)

# 防止将短暂弹跳直接判为有效抬升
lift_phase = [
    r for r in trace
    if r["phase"] == "lift"
]

lifted_samples = [
    r for r in lift_phase
    if r["object_z"] > initial_xyz[2] + 0.02
]

lifted_dual_samples = [
    r for r in lifted_samples
    if r["dual"]
]

hold_dual_steps = sum(
    r["dual"] for r in trace
    if r["phase"] == "hold"
)

physical_pass = bool(
    alignment_error <= 0.02
    and stable_dual
    and hold_dual_steps >= 10
    and len(lifted_dual_samples) >= 10
    and final_xyz[2] > initial_xyz[2] + 0.015
)

print("\n========== B386.8.4 FINAL REPORT ==========")

print("ALIGNMENT_ERROR_M:", alignment_error)
print("FIXED_CONTACT_STEPS:", stats["fixed_steps"])
print("MOVING_CONTACT_STEPS:", stats["moving_steps"])
print("DUAL_CONTACT_STEPS:", stats["dual_steps"])
print("LONGEST_DUAL_CONTACT_RUN:", stats["longest_dual_run"])
print("HOLD_DUAL_CONTACT_STEPS:", hold_dual_steps)
print("LIFTED_SAMPLES:", len(lifted_samples))
print("LIFTED_DUAL_SAMPLES:", len(lifted_dual_samples))
print("MAX_LIFT_HEIGHT_M:", lift_height)
print("FINAL_OBJECT_XYZ:", final_xyz.tolist())
print("CONTACT_GEOMS:", stats["contact_geoms"])
print("PHYSICAL_GRASP_LIFT_SUCCESS:", physical_pass)

assert np.array_equal(
    contype_before,
    m.geom_contype,
), "COLLISION_MASK_MODIFIED"

assert np.array_equal(
    conaffinity_before,
    m.geom_conaffinity,
), "COLLISION_AFFINITY_MODIFIED"

report = {
    "stage": "B386.8.4",
    "version": 2,
    "simulation_only": True,
    "active_scale": 0.0,
    "act_training": False,
    "ppo_training": False,
    "object_body": name(
        mujoco.mjtObj.mjOBJ_BODY,
        obj_body,
    ),
    "object_geom_ids": sorted(obj_geoms),
    "alignment_error_m": alignment_error,
    "initial_xyz": initial_xyz.tolist(),
    "final_xyz": final_xyz.tolist(),
    "stats": stats,
    "hold_dual_steps": hold_dual_steps,
    "lifted_samples": len(lifted_samples),
    "lifted_dual_samples": len(lifted_dual_samples),
    "lift_height_m": lift_height,
    "physical_grasp_lift_success": physical_pass,
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

path = OUT / f"b386_8_4_grasp_v2_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("\nREPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("SIMULATION_ONLY: YES")
print("REAL_ROBOT_CONNECTION: NOT_REQUESTED")
print("SERIAL_CONNECTION: NOT_REQUESTED")
print("TORQUE_ENABLE: NOT_REQUESTED")
print("XML_MODIFIED: NO")
print("PPO_TRAINING: NO")

if physical_pass:
    print("\nB386_8_4_PHYSICAL_GRASP_LIFT_PASS")
else:
    print("\nB386_8_4_PHYSICAL_GRASP_LIFT_NOT_YET_VERIFIED")

print("\n========== B386_8_4_COMPLETE ==========")
