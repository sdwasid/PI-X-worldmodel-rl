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

assert SCENE.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.opt.gravity[2] < 0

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
    getid(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in names
]

qids = np.array([
    int(m.jnt_qposadr[j]) for j in jids
])

aids = np.array([
    getid(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in names
])

fixed = [
    getid(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

moving = [
    getid(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

fixed_set = set(fixed)
moving_set = set(moving)

oj = getid(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

ob = int(m.jnt_bodyid[oj])
oq = int(m.jnt_qposadr[oj])

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == ob
}

SUCCESS = np.array([
    -0.2308028088007109,
    -0.4507965591639376,
     0.6306494246884501,
     0.6163129191793735,
     0.01136267179840193,
     0.75,
])

EP32 = np.array([
    -0.2180949585832265,
     0.1560311583898421,
    -0.38067836052161685,
     1.6073743785455805,
     0.117281033783973,
     1.0,
])

OBJECT = np.array([
    0.29950909807054266,
    0.059884362837188204,
    0.125,
])

TIP_TARGET = OBJECT.copy()
TIP_TARGET[2] = 0.12

mask_type = m.geom_contype.copy()
mask_affinity = m.geom_conaffinity.copy()

def tip_state():
    f = np.mean(
        [d.geom_xpos[i] for i in fixed],
        axis=0
    )

    a = np.mean(
        [d.geom_xpos[i] for i in moving],
        axis=0
    )

    return (f + a) / 2

def forward_pose(q):
    mujoco.mj_resetData(m, d)

    d.qpos[qids] = q
    d.qpos[oq:oq+3] = OBJECT
    d.qpos[oq+3:oq+7] = [1, 0, 0, 0]

    mujoco.mj_forward(m, d)

    return tip_state().copy()

def solve_local_ik(seed):
    q = seed.copy()

    # 在原候选姿态附近微调指尖中心；
    # 限制每个前五关节最多变化15度。
    max_adjust = np.deg2rad(15.0)

    for _ in range(100):
        p = forward_pose(q)
        error = TIP_TARGET - p

        if np.linalg.norm(error) < 0.0005:
            break

        J = np.zeros((3, 5))

        for j in range(5):
            test = q.copy()
            test[j] += 1e-4

            p2 = forward_pose(test)
            J[:, j] = (p2 - p) / 1e-4

        damp = 0.03

        dq = J.T @ np.linalg.solve(
            J @ J.T + damp**2 * np.eye(3),
            error
        )

        q[:5] += np.clip(dq, -0.025, 0.025)

        q[:5] = np.clip(
            q[:5],
            seed[:5] - max_adjust,
            seed[:5] + max_adjust
        )

        for j in range(5):
            if m.jnt_limited[jids[j]]:
                lo, hi = m.jnt_range[jids[j]]
                q[j] = np.clip(q[j], lo, hi)

    return q

def contact_info():
    fc = False
    mc = False
    names_seen = set()
    max_pen = 0.0

    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)

        if g1 not in object_geoms and g2 not in object_geoms:
            continue

        other = g2 if g1 in object_geoms else g1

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

        names_seen.add(name)

        max_pen = max(
            max_pen,
            max(0.0, -float(c.dist))
        )

        if other in fixed_set:
            fc = True

        if other in moving_set:
            mc = True

    return {
        "fixed": fc,
        "moving": mc,
        "dual": bool(fc and mc),
        "names": sorted(names_seen),
        "max_pen_m": max_pen,
    }

def test_candidate(alpha):
    seed = (
        (1.0 - alpha) * EP32
        + alpha * SUCCESS
    )

    q = solve_local_ik(seed)
    p = forward_pose(q)

    alignment_mm = float(
        np.linalg.norm(p - TIP_TARGET) * 1000
    )

    initial = contact_info()

    initial_pen_mm = initial["max_pen_m"] * 1000

    result = {
        "alpha": alpha,
        "q_rad": q.tolist(),
        "q_deg": np.rad2deg(q).tolist(),
        "alignment_mm": alignment_mm,
        "initial_pen_mm": initial_pen_mm,
        "first_dual_step": None,
        "first_dual_drift_mm": None,
        "first_body_step": None,
        "closure_dual_steps": 0,
        "hold_dual_steps": 0,
        "last50_dual_steps": 0,
        "prelift_drift_mm": None,
        "settlement_drift_mm": None,
        "pass": False,
        "status": "NOT_RUN",
    }

    if (
        alignment_mm > 3.0
        or initial_pen_mm > 0.5
    ):
        result["status"] = "STATIC_REJECTED"
        return result

    # 真实 MuJoCo 物理闭合：保留原始重力和碰撞。
    mujoco.mj_resetData(m, d)

    d.qpos[qids] = q
    d.ctrl[aids] = q

    d.qpos[oq:oq+3] = OBJECT
    d.qpos[oq+3:oq+7] = [1, 0, 0, 0]

    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    for _ in range(100):
        mujoco.mj_step(m, d)

    settled = d.xpos[ob].copy()

    result["settlement_drift_mm"] = float(
        np.linalg.norm(settled[:2] - OBJECT[:2]) * 1000
    )

    if (
        result["settlement_drift_mm"] > 6.0
        or not 0.11 <= settled[2] <= 0.14
    ):
        result["status"] = "SETTLEMENT_REJECTED"
        return result

    step = 0

    for angle in np.linspace(float(q[5]), -0.10, 35):
        d.ctrl[aids[5]] = float(angle)

        for _ in range(20):
            mujoco.mj_step(m, d)
            step += 1

            c = contact_info()
            obj = d.xpos[ob].copy()

            drift_mm = float(
                np.linalg.norm(
                    obj[:2] - settled[:2]
                ) * 1000
            )

            if (
                c["names"]
                and result["first_body_step"] is None
            ):
                result["first_body_step"] = step

            if c["dual"]:
                result["closure_dual_steps"] += 1

                if result["first_dual_step"] is None:
                    result["first_dual_step"] = step
                    result["first_dual_drift_mm"] = drift_mm

    for i in range(200):
        mujoco.mj_step(m, d)

        c = contact_info()

        if c["dual"]:
            result["hold_dual_steps"] += 1

            if i >= 150:
                result["last50_dual_steps"] += 1

    final_obj = d.xpos[ob].copy()

    result["prelift_drift_mm"] = float(
        np.linalg.norm(
            final_obj[:2] - settled[:2]
        ) * 1000
    )

    result["final_gripper_rad"] = float(
        d.qpos[qids[5]]
    )

    result["final_dual"] = bool(
        contact_info()["dual"]
    )

    result["status"] = "TESTED"

    result["pass"] = bool(
        result["first_dual_step"] is not None
        and result["first_dual_drift_mm"] <= 3.0
        and result["hold_dual_steps"] >= 180
        and result["last50_dual_steps"] >= 45
        and result["prelift_drift_mm"] <= 5.0
        and result["final_dual"]
    )

    return result

print("========== B386.8.33 GRASP OPTIMIZATION ==========")

print("OBJECT_XYZ:", OBJECT.tolist())
print("TIP_TARGET_XYZ:", TIP_TARGET.tolist())
print("CANDIDATES: 5")
print("SIMULATION_ONLY: YES")

results = []

for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    r = test_candidate(alpha)
    results.append(r)

    print("\n===== CANDIDATE =====")
    print("ALPHA:", alpha)
    print("STATUS:", r["status"])
    print("ALIGNMENT_MM:", round(r["alignment_mm"], 3))
    print("INITIAL_PEN_MM:", round(r["initial_pen_mm"], 3))
    print("FIRST_DUAL_STEP:", r["first_dual_step"])
    print("FIRST_DUAL_DRIFT_MM:", r["first_dual_drift_mm"])
    print("HOLD_DUAL_STEPS:", r["hold_dual_steps"])
    print("LAST50_DUAL_STEPS:", r["last50_dual_steps"])
    print("PRELIFT_DRIFT_MM:", r["prelift_drift_mm"])
    print("PASS:", r["pass"])

valid = [
    r for r in results
    if r["status"] == "TESTED"
]

ranked = sorted(
    valid,
    key=lambda r: (
        not r["pass"],
        -(r["hold_dual_steps"]),
        float("inf")
        if r["first_dual_drift_mm"] is None
        else r["first_dual_drift_mm"],
        float("inf")
        if r["prelift_drift_mm"] is None
        else r["prelift_drift_mm"],
    )
)

print("\n========== B386.8.33 FINAL REPORT ==========")

print("TOTAL_CANDIDATES:", len(results))
print("DYNAMIC_TESTED:", len(valid))
print("PASS_COUNT:", sum(r["pass"] for r in results))

if ranked:
    best = ranked[0]

    print("BEST_ALPHA:", best["alpha"])
    print("BEST_STATUS:", best["status"])
    print("BEST_Q_RAD:", best["q_rad"])
    print("BEST_Q_DEG:", best["q_deg"])
    print("BEST_FIRST_DUAL_STEP:", best["first_dual_step"])
    print(
        "BEST_FIRST_DUAL_DRIFT_MM:",
        best["first_dual_drift_mm"]
    )
    print("BEST_HOLD_DUAL_STEPS:", best["hold_dual_steps"])
    print("BEST_PRELIFT_DRIFT_MM:", best["prelift_drift_mm"])
    print("BEST_PASS:", best["pass"])
else:
    print("BEST_STATUS: NO_VALID_DYNAMIC_CANDIDATE")

assert np.array_equal(
    mask_type, m.geom_contype
)

assert np.array_equal(
    mask_affinity, m.geom_conaffinity
)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

path = OUT / f"b386_8_33_optimization_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump(
        {
            "stage": "B386.8.33",
            "simulation_only": True,
            "active_scale": 0.0,
            "candidates": results,
            "best": ranked[0] if ranked else None,
            "lift_tested": False,
            "act_autonomous_success_verified": False,
            "ppo_improvement_verified": False,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )

print("REPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("GRAVITY_ENABLED: YES")
print("COLLISION_MASKS_UNCHANGED: YES")
print("XML_MODIFIED: NO")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_33_COMPLETE")
