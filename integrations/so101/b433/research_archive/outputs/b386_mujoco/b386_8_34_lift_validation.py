import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b386_mujoco")
REPORT = OUT / (
    "b386_8_33_optimization_"
    "20261109_161023_689759.json"
)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

assert REPORT.is_file(), "REPORT_NOT_FOUND"
assert SCENE.is_file(), "SCENE_NOT_FOUND"

source = json.loads(REPORT.read_text(encoding="utf-8"))

selected = sorted(
    [
        r for r in source["candidates"]
        if r["pass"] and float(r["alpha"]) < 1.0
    ],
    key=lambda r: float(r["alpha"])
)

print("========== B386.8.34 LIFT VALIDATION ==========")
print("PASSED_NONBASELINE_COUNT:", len(selected))
print("SELECTED_ALPHA:", [r["alpha"] for r in selected])

if not selected:
    print("NO_NONBASELINE_PASS: TRUE")
    print("B386_8_34_COMPLETE")
    raise SystemExit(0)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)
ikd = mujoco.MjData(m)

assert float(m.opt.gravity[2]) < 0

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, f"NOT_FOUND: {name}"
    return int(i)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
]

qids = np.array([
    int(m.jnt_qposadr[j]) for j in jids
])

aids = np.array([
    getid(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in names
])

fixed = {
    getid(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
}

moving = {
    getid(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
}

oj = getid(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

ob = int(m.jnt_bodyid[oj])
oq = int(m.jnt_qposadr[oj])

ogeoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == ob
}

OBJECT = np.array([
    0.29950909807054266,
    0.059884362837188204,
    0.125,
])

contype_before = m.geom_contype.copy()
affinity_before = m.geom_conaffinity.copy()

def tip_center(data):
    f = np.mean(
        [data.geom_xpos[i] for i in fixed],
        axis=0
    )
    a = np.mean(
        [data.geom_xpos[i] for i in moving],
        axis=0
    )
    return (f + a) / 2

def contact_state():
    fc = False
    mc = False
    others = set()

    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)

        if g1 not in ogeoms and g2 not in ogeoms:
            continue

        other = g2 if g1 in ogeoms else g1

        body = int(m.geom_bodyid[other])
        name = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, other
            ) or f"geom_{other}"
        )

        body_name = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, body
            ) or ""
        )

        if (
            body == 0
            or "table" in name.lower()
            or "table" in body_name.lower()
        ):
            continue

        others.add(name)
        fc |= other in fixed
        mc |= other in moving

    return bool(fc and mc), sorted(others)

def solve_ik(target, arm_start, grip):
    # 使用独立的 MjData 做运动学求解，
    # 不改变真实物理仿真的状态。
    ikd.qpos[:] = d.qpos
    ikd.qvel[:] = 0

    q = np.asarray(arm_start, dtype=float).copy()
    error_norm = float("inf")

    for _ in range(160):
        ikd.qpos[qids[:5]] = q
        ikd.qpos[qids[5]] = grip
        mujoco.mj_forward(m, ikd)

        center = tip_center(ikd).copy()
        err = np.asarray(target) - center
        error_norm = float(np.linalg.norm(err))

        if error_norm < 0.002:
            break

        J = np.zeros((3, 5))

        for j in range(5):
            ikd.qpos[qids[j]] = q[j] + 1e-4
            mujoco.mj_forward(m, ikd)

            plus = tip_center(ikd).copy()
            J[:, j] = (plus - center) / 1e-4

            ikd.qpos[qids[j]] = q[j]

        dq = J.T @ np.linalg.solve(
            J @ J.T + 0.03**2 * np.eye(3),
            err
        )

        q += np.clip(dq, -0.03, 0.03)

        for j in range(5):
            if m.jnt_limited[jids[j]]:
                lo, hi = m.jnt_range[jids[j]]
                q[j] = np.clip(q[j], lo, hi)

    ikd.qpos[qids[:5]] = q
    ikd.qpos[qids[5]] = grip
    mujoco.mj_forward(m, ikd)

    error_norm = float(np.linalg.norm(
        np.asarray(target) - tip_center(ikd)
    ))

    return q, error_norm

def run(candidate):
    alpha = float(candidate["alpha"])
    q = np.asarray(candidate["q_rad"], dtype=float)

    assert q.shape == (6,)
    assert np.isfinite(q).all()

    mujoco.mj_resetData(m, d)

    d.qpos[qids] = q
    d.ctrl[aids] = q

    d.qpos[oq:oq+3] = OBJECT
    d.qpos[oq+3:oq+7] = [1, 0, 0, 0]

    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    initial_dual, initial_contacts = contact_state()

    result = {
        "alpha": alpha,
        "q_rad": q.tolist(),
        "initial_contacts": initial_contacts,
        "initial_dual": initial_dual,
        "status": "STARTED",
        "hold_dual_steps": 0,
        "lifted_dual_steps": 0,
        "max_lift_m": 0.0,
        "final_lift_m": 0.0,
        "max_ik_error_m": 0.0,
        "physical_lift_pass": False,
    }

    # 从无初始接触的有效候选开始。
    if initial_contacts:
        result["status"] = "INITIAL_CONTACT_REJECTED"
        return result

    for _ in range(100):
        mujoco.mj_step(m, d)

    settled = d.xpos[ob].copy()

    settlement_drift = float(np.linalg.norm(
        settled[:2] - OBJECT[:2]
    ))

    result["settlement_xy_drift_m"] = settlement_drift
    result["settled_xyz"] = settled.tolist()

    if (
        settlement_drift > 0.006
        or not 0.11 <= settled[2] <= 0.14
    ):
        result["status"] = "SETTLEMENT_REJECTED"
        return result

    closure_dual = 0

    for angle in np.linspace(float(q[5]), -0.10, 35):
        d.ctrl[aids[5]] = float(angle)

        for _ in range(20):
            mujoco.mj_step(m, d)
            dual, _ = contact_state()
            closure_dual += int(dual)

    result["closure_dual_steps"] = closure_dual

    for _ in range(200):
        mujoco.mj_step(m, d)
        dual, _ = contact_state()
        result["hold_dual_steps"] += int(dual)

    hold_obj = d.xpos[ob].copy()

    result["prelift_xy_drift_m"] = float(
        np.linalg.norm(hold_obj[:2] - settled[:2])
    )

    hold_dual, _ = contact_state()

    # 物理抬升只对达到稳定双侧夹持的候选执行。
    if (
        result["hold_dual_steps"] < 180
        or not hold_dual
        or result["prelift_xy_drift_m"] > 0.005
    ):
        result["status"] = "HOLD_REJECTED"
        return result

    lift_start = tip_center(d).copy()
    arm_q = d.qpos[qids[:5]].copy()
    grip_q = float(d.qpos[qids[5]])

    max_z = float(settled[2])
    lifted_samples = 0

    for k in range(1, 13):
        goal = lift_start.copy()
        goal[2] += 0.08 * k / 12

        goal_q, ik_error = solve_ik(
            goal, arm_q, grip_q
        )

        result["max_ik_error_m"] = max(
            result["max_ik_error_m"],
            ik_error
        )

        if (
            not np.isfinite(goal_q).all()
            or ik_error > 0.01
        ):
            result["status"] = "LIFT_IK_REJECTED"
            return result

        d.ctrl[aids[:5]] = goal_q
        d.ctrl[aids[5]] = -0.10

        for _ in range(30):
            mujoco.mj_step(m, d)

            obj = d.xpos[ob].copy()
            max_z = max(max_z, float(obj[2]))

            dual, _ = contact_state()

            if obj[2] > settled[2] + 0.02:
                lifted_samples += 1
                result["lifted_dual_steps"] += int(dual)

        arm_q = d.qpos[qids[:5]].copy()
        grip_q = float(d.qpos[qids[5]])

    final_obj = d.xpos[ob].copy()
    final_dual, final_contacts = contact_state()

    result["max_lift_m"] = float(max_z - settled[2])
    result["final_lift_m"] = float(
        final_obj[2] - settled[2]
    )
    result["lifted_samples"] = lifted_samples
    result["final_dual"] = final_dual
    result["final_contacts"] = final_contacts
    result["final_xyz"] = final_obj.tolist()

    result["physical_lift_pass"] = bool(
        result["hold_dual_steps"] >= 180
        and result["lifted_dual_steps"] >= 10
        and result["max_lift_m"] >= 0.06
        and result["final_lift_m"] >= 0.06
        and final_dual
    )

    result["status"] = "PASS" if result[
        "physical_lift_pass"
    ] else "LIFT_FAILED"

    return result

results = []

for candidate in selected:
    r = run(candidate)
    results.append(r)

    print("\n===== CANDIDATE RESULT =====")
    print("ALPHA:", r["alpha"])
    print("STATUS:", r["status"])
    print("HOLD_DUAL_STEPS:", r["hold_dual_steps"])
    print("LIFTED_DUAL_STEPS:", r["lifted_dual_steps"])
    print("MAX_LIFT_M:", r["max_lift_m"])
    print("FINAL_LIFT_M:", r["final_lift_m"])
    print("PHYSICAL_LIFT_PASS:", r["physical_lift_pass"])

assert np.array_equal(
    contype_before, m.geom_contype
)
assert np.array_equal(
    affinity_before, m.geom_conaffinity
)

passing = [
    r for r in results
    if r["physical_lift_pass"]
]

print("\n========== B386.8.34 FINAL REPORT ==========")
print("TESTED_NONBASELINE:", len(results))
print("PHYSICAL_LIFT_PASS_COUNT:", len(passing))

for r in results:
    print(
        "ALPHA:", r["alpha"],
        "STATUS:", r["status"],
        "HOLD:", r["hold_dual_steps"],
        "LIFTED_DUAL:", r["lifted_dual_steps"],
        "MAX_LIFT_CM:", round(r["max_lift_m"] * 100, 3),
        "FINAL_LIFT_CM:", round(r["final_lift_m"] * 100, 3)
    )

if passing:
    # 优先选择更接近 Episode 32 的成功构型。
    best = min(passing, key=lambda r: r["alpha"])

    print("BEST_NONBASELINE_ALPHA:", best["alpha"])
    print("BEST_NONBASELINE_Q_RAD:", best["q_rad"])
    print("BEST_NONBASELINE_FINAL_LIFT_CM:",
          best["final_lift_m"] * 100)
else:
    print("BEST_NONBASELINE_ALPHA: NONE")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

path = OUT / f"b386_8_34_lift_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump({
        "stage": "B386.8.34",
        "simulation_only": True,
        "active_scale": 0.0,
        "results": results,
        "best_nonbaseline": (
            min(passing, key=lambda r: r["alpha"])
            if passing else None
        ),
        "act_autonomous_success_verified": False,
        "ppo_improvement_verified": False,
    }, f, indent=2, ensure_ascii=False)

print("REPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("GRAVITY_ENABLED: YES")
print("COLLISION_MASKS_UNCHANGED: YES")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_34_COMPLETE")
