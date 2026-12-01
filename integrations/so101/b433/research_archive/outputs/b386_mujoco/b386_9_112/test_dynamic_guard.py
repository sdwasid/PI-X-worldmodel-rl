import os
import sys
import json
from pathlib import Path
from collections import Counter

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for k in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(k), k

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_112"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_107/act_dispatch_gate_report.json"
)

sys.path.insert(
    0,
    str(ROOT / "b386_9_100")
)

from action_converter import (
    SO101ACTActionConverter,
    NAMES,
)

assert SCENE.is_file()
assert SOURCE.is_file()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

converter = SO101ACTActionConverter(model)

report = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

assert report["stage"] == "B386.9.107"

selected = next(
    r for r in report["records"]
    if r["sample_index"] == 0
)

assert selected["status"] == "ACCEPTED"

act_action = np.asarray(
    selected["predicted_action"],
    dtype=float,
)

target = converter.convert_strict(act_action)

assert target.shape == (6,)

MAX_MOVEMENT_DEG = 2.0
MAX_VELOCITY_RAD_S = 3.0
PHYSICS_STEPS_PER_DECISION = 7

joint_ids = []

for name in NAMES:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    assert jid >= 0
    joint_ids.append(jid)

qpos_ids = np.asarray(
    [
        int(model.jnt_qposadr[j])
        for j in joint_ids
    ],
    dtype=int,
)

dof_ids = np.asarray(
    [
        int(model.jnt_dofadr[j])
        for j in joint_ids[:5]
    ],
    dtype=int,
)

arm_aids = converter.actuator_ids[:5]
gripper_aid = converter.actuator_ids[5]


def geom_name(gid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid),
        )
        or f"geom_{int(gid)}"
    )


def collision_flags():
    result = set()

    for i in range(data.ncon):
        c = data.contact[i]

        if not np.isfinite(c.dist):
            raise RuntimeError("NONFINITE_CONTACT")

        if c.dist > 0:
            continue

        n1 = geom_name(c.geom1)
        n2 = geom_name(c.geom2)

        bins = [
            n for n in (n1, n2)
            if n.startswith("b386_visual_bin")
        ]

        if len(bins) != 1:
            continue

        b = bins[0]
        other = n2 if n1 == b else n1

        if other == "b386_object_geom":
            if b.endswith("_floor"):
                result.add("SUPPORT")
            else:
                result.add("OBJECT_WALL")
        else:
            result.add("ROBOT_BIN")

    return result


def evaluate_guard(displacement_deg, velocity, categories):
    """
    纯检测函数。

    这属于物理步后的检测，不是硬实时约束。
    """

    delta = np.asarray(displacement_deg, dtype=float)
    vel = np.asarray(velocity, dtype=float)

    if delta.shape != (5,) or vel.shape != (5,):
        return "INVALID_STATE"

    if not np.isfinite(delta).all():
        return "NONFINITE_DISPLACEMENT"

    if not np.isfinite(vel).all():
        return "NONFINITE_VELOCITY"

    if np.any(np.abs(delta) > MAX_MOVEMENT_DEG):
        return "MOVEMENT_LIMIT"

    if np.any(np.abs(vel) > MAX_VELOCITY_RAD_S):
        return "VELOCITY_LIMIT"

    if "ROBOT_BIN" in categories:
        return "ROBOT_BIN_COLLISION"

    if "OBJECT_WALL" in categories:
        return "OBJECT_WALL_COLLISION"

    return None


print("========== B386.9.112 GUARD UNIT TEST ==========")

assert evaluate_guard(
    np.zeros(5), np.zeros(5), set()
) is None

assert evaluate_guard(
    np.array([2.1, 0, 0, 0, 0]),
    np.zeros(5),
    set(),
) == "MOVEMENT_LIMIT"

assert evaluate_guard(
    np.zeros(5),
    np.array([3.1, 0, 0, 0, 0]),
    set(),
) == "VELOCITY_LIMIT"

assert evaluate_guard(
    np.zeros(5),
    np.zeros(5),
    {"ROBOT_BIN"},
) == "ROBOT_BIN_COLLISION"

assert evaluate_guard(
    np.zeros(5),
    np.zeros(5),
    {"OBJECT_WALL"},
) == "OBJECT_WALL_COLLISION"

assert evaluate_guard(
    np.zeros(5),
    np.zeros(5),
    {"SUPPORT"},
) is None

assert evaluate_guard(
    np.array([np.nan, 0, 0, 0, 0]),
    np.zeros(5),
    set(),
) == "NONFINITE_DISPLACEMENT"

assert evaluate_guard(
    np.zeros(5),
    np.array([np.inf, 0, 0, 0, 0]),
    set(),
) == "NONFINITE_VELOCITY"

print("GUARD_UNIT_TESTS: 8/8 PASS", flush=True)

print("\n========== PHYSICS GUARD TEST ==========", flush=True)

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

initial_q = data.qpos[qpos_ids].copy()

assert converter.check_limits(initial_q).all()

data.ctrl[converter.actuator_ids] = initial_q

held_gripper = float(data.ctrl[gripper_aid])

records = []
contact_counter = Counter()

stop_reason = None
physics_steps = 0

max_observed_delta = 0.0
max_observed_velocity = 0.0

# 使用已有ACT预测，不重新运行ACT。
# 两次仿真决策，重点验证逐物理步监控。
for decision in range(2):

    start_q = data.qpos[qpos_ids[:5]].copy()

    delta_target = np.clip(
        target[:5] - start_q,
        -np.deg2rad(MAX_MOVEMENT_DEG),
        np.deg2rad(MAX_MOVEMENT_DEG),
    )

    limited_target = start_q + delta_target

    full_target = np.concatenate(
        [limited_target, [held_gripper]]
    )

    if not converter.check_limits(full_target).all():
        stop_reason = "CONTROL_TARGET_OUT_OF_RANGE"
        break

    # 先检查当前状态。
    before_flags = collision_flags()

    if "ROBOT_BIN" in before_flags:
        stop_reason = "INITIAL_ROBOT_BIN_COLLISION"
        break

    if "OBJECT_WALL" in before_flags:
        stop_reason = "INITIAL_OBJECT_WALL_COLLISION"
        break

    data.ctrl[arm_aids] = limited_target
    data.ctrl[gripper_aid] = held_gripper

    for substep in range(PHYSICS_STEPS_PER_DECISION):

        mujoco.mj_step(model, data)
        physics_steps += 1

        q = data.qpos[qpos_ids[:5]].copy()
        qvel = data.qvel[dof_ids].copy()

        displacement = np.rad2deg(q - start_q)

        flags = collision_flags()

        for category in flags:
            contact_counter[category] += 1

        if np.isfinite(displacement).all():
            max_observed_delta = max(
                max_observed_delta,
                float(np.max(np.abs(displacement))),
            )

        if np.isfinite(qvel).all():
            max_observed_velocity = max(
                max_observed_velocity,
                float(np.max(np.abs(qvel))),
            )

        reason = evaluate_guard(
            displacement,
            qvel,
            flags,
        )

        records.append({
            "decision": decision,
            "substep": substep + 1,
            "physics_time_s": float(data.time),
            "displacement_deg": [
                float(v) if np.isfinite(v) else None
                for v in displacement
            ],
            "velocity_rad_s": [
                float(v) if np.isfinite(v) else None
                for v in qvel
            ],
            "contacts": sorted(flags),
            "guard_reason": reason,
        })

        if reason is not None:
            stop_reason = reason

            # 尽可能撤销位置目标偏差，
            # 但不再执行物理步。
            # 这不能消除已经发生的超限。
            if np.isfinite(q).all():
                data.ctrl[arm_aids] = np.clip(
                    q,
                    converter.ctrl_ranges[:5, 0],
                    converter.ctrl_ranges[:5, 1],
                )

            print(
                "GUARD_TRIGGERED:",
                stop_reason,
                "DECISION:",
                decision,
                "SUBSTEP:",
                substep + 1,
                flush=True,
            )
            break

    if stop_reason is not None:
        break

    print(
        "DECISION:",
        decision,
        "COMPLETED",
        flush=True,
    )

print("\n========== RESULT ==========", flush=True)

print("PHYSICS_STEPS:", physics_steps)
print("MAX_OBSERVED_DELTA_DEG:", round(max_observed_delta, 6))
print(
    "MAX_OBSERVED_VELOCITY_RAD_S:",
    round(max_observed_velocity, 6),
)
print("STOP_REASON:", stop_reason or "NONE")
print("CONTACT_STEPS:", dict(contact_counter))

result = {
    "stage": "B386.9.112",
    "act_sample_index": 0,
    "physics_steps": physics_steps,
    "max_observed_delta_deg": max_observed_delta,
    "max_observed_velocity_rad_s": max_observed_velocity,
    "stop_reason": stop_reason,
    "contact_steps": dict(contact_counter),
    "records": records,
    "movement_threshold_deg": MAX_MOVEMENT_DEG,
    "velocity_threshold_rad_s": MAX_VELOCITY_RAD_S,
    "post_step_guard_implemented": True,
    "hard_motion_limit_guaranteed": False,
    "collision_detection_complete": False,
    "act_inference_executed": False,
    "gripper_active_control": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "dynamic_guard_report.json"

path.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========", flush=True)
print("GUARD_UNIT_TESTS: PASS", flush=True)
print("ACT70_RECORDED_ACTION_USED: YES", flush=True)
print("PER_PHYSICS_STEP_MONITOR: PASS", flush=True)
print("MOVEMENT_MONITOR: ENABLED", flush=True)
print("VELOCITY_MONITOR: ENABLED", flush=True)
print("COLLISION_MONITOR: ENABLED", flush=True)
print("HARD_MOTION_LIMIT_VERIFIED: NO", flush=True)
print("GRIPPER_PHYSICAL_MAPPING_VERIFIED: NO", flush=True)
print("PPO_TRAINING_READY: NO", flush=True)

print("\n========== SAFETY ==========", flush=True)
print("ORIGINAL_XML_MODIFIED: NO", flush=True)
print("REAL_ROBOT_CONNECTION: NO", flush=True)
print("TORQUE_ENABLE: NO", flush=True)
print("PPO_TRAINING: NO", flush=True)
print("ACTIVE_SCALE: 0.0", flush=True)
print("REPORT:", path, flush=True)
print("B386_9_112_COMPLETE", flush=True)
