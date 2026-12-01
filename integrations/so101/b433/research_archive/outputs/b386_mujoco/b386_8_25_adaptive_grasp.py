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

# B386.8.24 已验证的最佳静态候选
EPISODE = 32

Q0 = np.array([
    -0.2180949585832265,
     0.1560311583898421,
    -0.38067836052161685,
     1.6073743785455805,
     0.117281033783973,
     1.0,
], dtype=float)

TARGET = np.array([
    0.29950909807054266,
    0.059884362837188204,
    0.125,
], dtype=float)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.opt.gravity[2] < 0

def getid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, f"NOT_FOUND: {name}"
    return int(i)

def name_of(kind, i):
    return (
        mujoco.mj_id2name(m, kind, int(i))
        or f"id_{i}"
    )

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in NAMES
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

aids = np.array([
    getid(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in NAMES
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
ov = int(m.jnt_dofadr[oj])

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == ob
}

assert object_geoms

masks_before = (
    m.geom_contype.copy(),
    m.geom_conaffinity.copy(),
)

def contact_state():
    fc = False
    mc = False
    table = False
    names = set()
    penetration = 0.0

    for k in range(d.ncon):
        c = d.contact[k]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        if (
            g1 not in object_geoms
            and g2 not in object_geoms
        ):
            continue

        other = (
            g2 if g1 in object_geoms else g1
        )

        gn = name_of(
            mujoco.mjtObj.mjOBJ_GEOM, other
        )

        body = int(m.geom_bodyid[other])

        bn = name_of(
            mujoco.mjtObj.mjOBJ_BODY, body
        )

        if (
            body == 0
            or "table" in gn.lower()
            or "table" in bn.lower()
        ):
            table = True
            continue

        names.add(gn)

        penetration = max(
            penetration,
            max(0.0, -float(c.dist))
        )

        if other in fixed:
            fc = True

        if other in moving:
            mc = True

    return {
        "fixed_tip": fc,
        "moving_tip": mc,
        "dual": bool(fc and mc),
        "table": table,
        "robot_contact_names": sorted(names),
        "max_robot_penetration_m": penetration,
    }

print("========== B386.8.25 ADAPTIVE GRASP ==========")

mujoco.mj_resetData(m, d)

d.qpos[qids] = Q0
d.ctrl[aids] = Q0

d.qpos[oq:oq+3] = TARGET
d.qpos[oq+3:oq+7] = [1, 0, 0, 0]

d.qvel[:] = 0

mujoco.mj_forward(m, d)

initial_contact = contact_state()

print("\n===== 1. INITIAL =====")
print("EPISODE:", EPISODE)
print("Q0_RAD:", Q0.tolist())
print("OBJECT_XYZ:", d.xpos[ob].tolist())
print("INITIAL_CONTACT:", initial_contact)

if (
    initial_contact["robot_contact_names"]
    or initial_contact["max_robot_penetration_m"] > 0
):
    raise SystemExit(
        "STOP: INITIAL_ROBOT_OBJECT_CONTACT"
    )

# ==================================================
# 2. 自然沉降
# ==================================================

for _ in range(100):
    mujoco.mj_step(m, d)

settled = d.xpos[ob].copy()

settle_drift = float(
    np.linalg.norm(
        settled[:2] - TARGET[:2]
    )
)

print("\n===== 2. SETTLEMENT =====")
print("SETTLED_XYZ:", settled.tolist())
print("SETTLE_XY_DRIFT_M:", settle_drift)
print("SETTLE_CONTACT:", contact_state())

if (
    settle_drift >= 0.005
    or not 0.11 <= settled[2] <= 0.14
):
    raise SystemExit(
        "STOP: INVALID_SETTLEMENT"
    )

# ==================================================
# 3. 自适应闭合
# ==================================================

print("\n===== 3. ADAPTIVE CLOSURE =====")

CLOSE_MIN = -0.10
STEPS_PER_TARGET = 10
DUAL_REQUIRED = 8
MAX_CLOSURE_DRIFT = 0.008

trace = []

consecutive_dual = 0
first_dual_step = None
stop_reason = None
stop_target = None

closure_steps = 0

for angle in np.linspace(
    float(Q0[5]),
    CLOSE_MIN,
    111,
):

    d.ctrl[aids[5]] = float(angle)

    for _ in range(STEPS_PER_TARGET):

        mujoco.mj_step(m, d)
        closure_steps += 1

        c = contact_state()

        obj = d.xpos[ob].copy()

        drift = float(
            np.linalg.norm(
                obj[:2] - settled[:2]
            )
        )

        arm_error_deg = float(
            np.max(
                np.abs(
                    np.rad2deg(
                        d.qpos[qids[:5]]
                        - d.ctrl[aids[:5]]
                    )
                )
            )
        )

        trace.append({
            "phase": "closure",
            "step": closure_steps,
            "target_gripper_rad": float(
                d.ctrl[aids[5]]
            ),
            "actual_gripper_rad": float(
                d.qpos[qids[5]]
            ),
            "object_xyz": obj.tolist(),
            "xy_drift_m": drift,
            "dual": c["dual"],
            "fixed": c["fixed_tip"],
            "moving": c["moving_tip"],
            "table": c["table"],
            "arm_error_deg": arm_error_deg,
            "contact_names": c["robot_contact_names"],
        })

        if c["dual"]:
            consecutive_dual += 1

            if first_dual_step is None:
                first_dual_step = closure_steps
        else:
            consecutive_dual = 0

        # 方块在获得稳定双侧接触前被推走，
        # 立即终止当前仿真实验。
        if drift > MAX_CLOSURE_DRIFT:
            stop_reason = "EXCESSIVE_XY_DRIFT"
            break

        if consecutive_dual >= DUAL_REQUIRED:
            stop_reason = "STABLE_DUAL_CONTACT_DETECTED"
            stop_target = float(angle)
            break

    if stop_reason:
        break

if stop_reason is None:
    stop_reason = "NO_STABLE_DUAL_CONTACT"

print("CLOSURE_STEPS:", closure_steps)
print("FIRST_DUAL_STEP:", first_dual_step)
print("STOP_REASON:", stop_reason)
print("STOP_TARGET_RAD:", stop_target)
print(
    "ACTUAL_GRIPPER_RAD:",
    float(d.qpos[qids[5]])
)

print(
    "OBJECT_XYZ_AT_STOP:",
    d.xpos[ob].tolist()
)

print(
    "XY_DRIFT_AT_STOP_M:",
    float(
        np.linalg.norm(
            d.xpos[ob][:2] - settled[:2]
        )
    )
)

# ==================================================
# 4. 保持夹持
# ==================================================

hold_dual = 0
last40_dual = 0
hold_count = 0

if stop_reason == "STABLE_DUAL_CONTACT_DETECTED":

    print("\n===== 4. HOLD =====")

    # 保持当前目标，不再向完全闭合方向运动。
    d.ctrl[aids[5]] = stop_target

    for i in range(120):
        mujoco.mj_step(m, d)

        c = contact_state()
        obj = d.xpos[ob].copy()

        drift = float(
            np.linalg.norm(
                obj[:2] - settled[:2]
            )
        )

        hold_count += 1
        hold_dual += int(c["dual"])

        if i >= 80:
            last40_dual += int(c["dual"])

        trace.append({
            "phase": "hold",
            "step": i + 1,
            "object_xyz": obj.tolist(),
            "xy_drift_m": drift,
            "dual": c["dual"],
            "fixed": c["fixed_tip"],
            "moving": c["moving_tip"],
            "table": c["table"],
            "actual_gripper_rad": float(
                d.qpos[qids[5]]
            ),
            "contact_names": c["robot_contact_names"],
        })

else:
    print("\n===== 4. HOLD SKIPPED =====")
    print("REASON:", stop_reason)

final_obj = d.xpos[ob].copy()

final_drift = float(
    np.linalg.norm(
        final_obj[:2] - settled[:2]
    )
)

hold_pass = bool(
    stop_reason == "STABLE_DUAL_CONTACT_DETECTED"
    and hold_dual >= 100
    and last40_dual >= 30
    and final_drift <= 0.008
)

assert np.array_equal(
    masks_before[0], m.geom_contype
)

assert np.array_equal(
    masks_before[1], m.geom_conaffinity
)

print("\n========== B386.8.25 FINAL REPORT ==========")

print("EPISODE:", EPISODE)
print("INITIAL_GRIPPER_RAD:", Q0[5])
print("CLOSURE_STEPS:", closure_steps)
print("FIRST_DUAL_STEP:", first_dual_step)
print("STOP_REASON:", stop_reason)
print("STOP_TARGET_RAD:", stop_target)
print("FINAL_GRIPPER_RAD:", float(d.qpos[qids[5]]))
print("HOLD_STEPS:", hold_count)
print("HOLD_DUAL_STEPS:", hold_dual)
print("LAST40_DUAL_STEPS:", last40_dual)
print("FINAL_OBJECT_XY_DRIFT_M:", final_drift)
print("FINAL_OBJECT_XYZ:", final_obj.tolist())
print("FINAL_CONTACT:", contact_state())
print("STABLE_HOLD_PASS:", hold_pass)
print("LIFT_TESTED: False")

report = {
    "stage": "B386.8.25",
    "episode": EPISODE,
    "initial_q_rad": Q0.tolist(),
    "initial_object_xyz": TARGET.tolist(),
    "settled_object_xyz": settled.tolist(),
    "closure_steps": closure_steps,
    "stop_reason": stop_reason,
    "stop_target_rad": stop_target,
    "hold_dual_steps": hold_dual,
    "last40_dual_steps": last40_dual,
    "final_xy_drift_m": final_drift,
    "stable_hold_pass": hold_pass,
    "lift_tested": False,
    "trace": trace,
    "simulation_only": True,
    "act_autonomous_success_verified": False,
    "ppo_improvement_verified": False,
}

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

path = (
    OUT
    / f"b386_8_25_adaptive_grasp_{stamp}.json"
)

with path.open("x", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=2,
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

print("\nB386_8_25_COMPLETE")
