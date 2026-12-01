import os
import json
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

SOURCE = (
    OUT / "b386_8_13_pose_search_v2_20261108_211730_129665.json"
)

SCREEN = (
    OUT / "b386_8_16_batch_20261108_212704_877351.json"
)

assert SCENE.is_file()
assert SOURCE.is_file()
assert SCREEN.is_file()

source = json.loads(SOURCE.read_text())
screen = json.loads(SCREEN.read_text())

best = screen["ranked_results"][0]

assert best["episode"] == 8
assert best["candidate_pass"] is True
assert np.allclose(best["offset_xy_m"], [0, -0.008])

pose = next(
    c for c in source["top_five_distinct_episodes"]
    if c["episode"] == 8
)

Q = np.asarray(pose["mujoco_q_rad"], dtype=float)
BASE = np.asarray(source["target_xyz"], dtype=float)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.opt.gravity[2] < 0
assert Q.shape == (6,)

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

def getname(kind, i):
    return mujoco.mj_id2name(m, kind, int(i)) or f"id_{i}"

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [getid(mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
qids = np.array([int(m.jnt_qposadr[j]) for j in jids])
aids = np.array([
    getid(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in names
])

fixed = {
    getid(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in (
        "fixed_jaw_sph_tip1",
        "fixed_jaw_sph_tip2",
        "fixed_jaw_sph_tip3",
    )
}

moving = {
    getid(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in (
        "moving_jaw_sph_tip1",
        "moving_jaw_sph_tip2",
        "moving_jaw_sph_tip3",
    )
}

oj = getid(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

ob = int(m.jnt_bodyid[oj])
oq = int(m.jnt_qposadr[oj])
ov = int(m.jnt_dofadr[oj])

ogeoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == ob
}

assert ogeoms

contype_before = m.geom_contype.copy()
affinity_before = m.geom_conaffinity.copy()

def tip():
    f = np.mean(
        [d.geom_xpos[i] for i in fixed],
        axis=0
    )
    a = np.mean(
        [d.geom_xpos[i] for i in moving],
        axis=0
    )
    return (f + a) / 2, float(np.linalg.norm(f - a))

def contact_state():
    f = False
    a = False
    names_seen = set()
    table = False
    max_pen = 0.0

    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)

        if g1 not in ogeoms and g2 not in ogeoms:
            continue

        other = g2 if g1 in ogeoms else g1
        body = int(m.geom_bodyid[other])

        gname = getname(mujoco.mjtObj.mjOBJ_GEOM, other)

        if body == 0 or gname == "b386_table":
            table = True
            continue

        names_seen.add(gname)
        max_pen = max(max_pen, max(0.0, -float(c.dist)))

        f |= other in fixed
        a |= other in moving

    return {
        "fixed": bool(f),
        "moving": bool(a),
        "dual": bool(f and a),
        "table": bool(table),
        "names": sorted(names_seen),
        "max_penetration_m": max_pen,
    }

print("========== B386.8.17 EPISODE 8 LIFT TEST ==========")

mujoco.mj_resetData(m, d)

d.qpos[qids] = Q
d.ctrl[aids] = Q
d.qvel[:] = 0

target = BASE.copy()
target[1] -= 0.008

d.qpos[oq:oq+3] = [target[0], target[1], 0.125]
d.qpos[oq+3:oq+7] = [1, 0, 0, 0]
d.qvel[ov:ov+6] = 0

mujoco.mj_forward(m, d)

start_contact = contact_state()
placed = d.xpos[ob].copy()

print("\n===== 1. INITIAL =====")
print("EPISODE:", pose["episode"])
print("OFFSET_XY_M:", best["offset_xy_m"])
print("OBJECT_XYZ:", placed.tolist())
print("INITIAL_CONTACTS:", start_contact)

assert not start_contact["names"], (
    "STOP: INITIAL_ROBOT_CONTACT"
)

for _ in range(100):
    mujoco.mj_step(m, d)

settled = d.xpos[ob].copy()
settle_contact = contact_state()

settle_drift = float(
    np.linalg.norm(settled[:2] - placed[:2])
)

print("\n===== 2. SETTLING =====")
print("SETTLED_XYZ:", settled.tolist())
print("SETTLED_CONTACTS:", settle_contact)
print("SETTLING_XY_DRIFT_M:", settle_drift)

assert settle_drift < 0.01, (
    "STOP: OBJECT_MOVED_DURING_SETTLING"
)

assert 0.11 < settled[2] < 0.14, (
    "STOP: INVALID_OBJECT_HEIGHT"
)

trace = []
contact_counts = {}

def step(n, phase):
    for _ in range(n):
        mujoco.mj_step(m, d)

        c = contact_state()
        p = d.xpos[ob].copy()
        center, gap = tip()

        for name in c["names"]:
            contact_counts[name] = (
                contact_counts.get(name, 0) + 1
            )

        trace.append({
            "phase": phase,
            "time": float(d.time),
            "object_xyz": p.tolist(),
            "tip_xyz": center.tolist(),
            "tip_gap_m": gap,
            "fixed": c["fixed"],
            "moving": c["moving"],
            "dual": c["dual"],
            "table": c["table"],
            "gripper_rad": float(d.qpos[qids[5]]),
            "object_tip_distance_m": float(
                np.linalg.norm(p - center)
            ),
        })

# 与 B386.8.16 保持一致：25 x 12 步闭合
print("\n===== 3. PHYSICAL CLOSURE =====")

for angle in np.linspace(float(Q[5]), -0.10, 25):
    d.ctrl[aids[5]] = float(angle)
    step(12, "closure")

step(100, "hold")

hold = [r for r in trace if r["phase"] == "hold"]
hold_dual = sum(r["dual"] for r in hold)

print("HOLD_DUAL_STEPS:", hold_dual)
print("GRIPPER_ACTUAL_RAD:", float(d.qpos[qids[5]]))
print("OBJECT_AFTER_HOLD:", d.xpos[ob].tolist())

# 抬升目标采用前五关节逆运动学。
# IK 仅计算控制目标，真实执行仍需物理步进。
def solve_ik(target_xyz, start):
    saved = d.qpos.copy()
    q = np.array(start, dtype=float).copy()

    try:
        for _ in range(160):
            d.qpos[qids[:5]] = q
            mujoco.mj_forward(m, d)
            p, _ = tip()
            err = target_xyz - p

            if np.linalg.norm(err) < 0.003:
                break

            jac = np.zeros((3, 5))

            for j in range(5):
                d.qpos[qids[j]] = q[j] + 1e-4
                mujoco.mj_forward(m, d)
                p2, _ = tip()
                jac[:, j] = (p2 - p) / 1e-4
                d.qpos[qids[j]] = q[j]

            damp = 0.03
            delta = jac.T @ np.linalg.solve(
                jac @ jac.T + damp**2 * np.eye(3),
                err,
            )
            q += np.clip(delta, -0.04, 0.04)

            for j in range(5):
                if m.jnt_limited[jids[j]]:
                    lo, hi = m.jnt_range[jids[j]]
                    q[j] = np.clip(q[j], lo, hi)

        d.qpos[qids[:5]] = q
        mujoco.mj_forward(m, d)
        achieved, _ = tip()
        residual = float(np.linalg.norm(achieved - target_xyz))

    finally:
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)

    return q, residual

print("\n===== 4. PHYSICAL LIFT =====")

lift_start, _ = tip()
arm_start = d.qpos[qids[:5]].copy()

max_ik_error = 0.0

for k in range(1, 13):
    goal = lift_start.copy()
    goal[2] += 0.08 * k / 12

    q_goal, ik_error = solve_ik(goal, arm_start)
    max_ik_error = max(max_ik_error, ik_error)

    d.ctrl[aids[:5]] = q_goal
    d.ctrl[aids[5]] = -0.10

    step(30, "lift")

    if k % 3 == 0:
        c = contact_state()
        p = d.xpos[ob].copy()
        print(
            "LIFT_STEP:", k,
            "OBJECT_DELTA_Z_M:",
            round(float(p[2] - settled[2]), 5),
            "DUAL_NOW:", c["dual"],
            "TABLE_NOW:", c["table"],
        )

lift = [r for r in trace if r["phase"] == "lift"]

lifted = [
    r for r in lift
    if r["object_xyz"][2] > settled[2] + 0.02
]

lifted_dual = [r for r in lifted if r["dual"]]
lifted_no_table = [r for r in lifted if not r["table"]]

final_obj = d.xpos[ob].copy()
max_z = max(r["object_xyz"][2] for r in trace)

# 核验上升过程中大部分时间维持双侧指尖接触，
# 且抬升后不依赖桌面支撑。
dual_fraction = (
    len(lifted_dual) / len(lifted)
    if lifted else 0.0
)

no_table_fraction = (
    len(lifted_no_table) / len(lifted)
    if lifted else 0.0
)

physical_pass = bool(
    hold_dual >= 10
    and len(lifted) >= 30
    and dual_fraction >= 0.8
    and no_table_fraction >= 0.9
    and float(final_obj[2] - settled[2]) >= 0.06
    and max_ik_error <= 0.02
)

assert np.array_equal(contype_before, m.geom_contype)
assert np.array_equal(affinity_before, m.geom_conaffinity)

print("\n========== B386.8.17 FINAL REPORT ==========")

print("EPISODE:", pose["episode"])
print("OFFSET_XY_M:", best["offset_xy_m"])
print("INITIAL_PENETRATION_M:", start_contact["max_penetration_m"])
print("SETTLING_XY_DRIFT_M:", settle_drift)
print("HOLD_DUAL_STEPS:", hold_dual)
print("LIFTED_STEPS:", len(lifted))
print("LIFTED_DUAL_STEPS:", len(lifted_dual))
print("LIFTED_DUAL_FRACTION:", dual_fraction)
print("LIFTED_NO_TABLE_FRACTION:", no_table_fraction)
print("MAX_IK_ERROR_M:", max_ik_error)
print("MAX_OBJECT_LIFT_M:", float(max_z - settled[2]))
print("FINAL_OBJECT_LIFT_M:", float(final_obj[2] - settled[2]))
print("FINAL_OBJECT_XYZ:", final_obj.tolist())
print("CONTACT_GEOMS:", contact_counts)
print("PHYSICAL_GRASP_LIFT_PASS:", physical_pass)

report = {
    "stage": "B386.8.17",
    "source_episode": 8,
    "offset_xy_m": best["offset_xy_m"],
    "initial_object_xyz": settled.tolist(),
    "final_object_xyz": final_obj.tolist(),
    "hold_dual_steps": hold_dual,
    "lifted_steps": len(lifted),
    "lifted_dual_steps": len(lifted_dual),
    "lifted_dual_fraction": dual_fraction,
    "lifted_no_table_fraction": no_table_fraction,
    "max_ik_error_m": max_ik_error,
    "physical_grasp_lift_pass": physical_pass,
    "contact_geoms": contact_counts,
    "trace": trace,
    "simulation_only": True,
    "act_autonomous_success_verified": False,
    "ppo_improvement_verified": False,
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
path = OUT / f"b386_8_17_lift_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\nREPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("GRAVITY_ENABLED: YES")
print("COLLISION_MASKS_UNCHANGED: YES")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_17_COMPLETE")
