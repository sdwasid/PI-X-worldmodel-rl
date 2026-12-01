import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_117"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_107/act_dispatch_gate_report.json"
)

assert SCENE.is_file()
assert SOURCE.is_file()

sys.path.insert(
    0,
    str(ROOT / "b386_9_100")
)

from action_converter import (
    SO101ACTActionConverter,
    NAMES,
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
real = mujoco.MjData(model)
shadow = mujoco.MjData(model)

converter = SO101ACTActionConverter(model)

source = json.loads(SOURCE.read_text())

record = next(
    r for r in source["records"]
    if r["sample_index"] == 0
)

assert record["status"] == "ACCEPTED"

act_action = np.asarray(
    record["predicted_action"],
    dtype=float,
)

act_target = converter.convert_strict(act_action)

joint_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    for name in NAMES
]

assert all(j >= 0 for j in joint_ids)

qids = np.asarray(
    [int(model.jnt_qposadr[j]) for j in joint_ids],
    dtype=int,
)

dids = np.asarray(
    [int(model.jnt_dofadr[j]) for j in joint_ids[:5]],
    dtype=int,
)

arm_aids = converter.actuator_ids[:5]
gripper_aid = converter.actuator_ids[5]

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
STATE_SIZE = mujoco.mj_stateSize(
    model,
    STATE_SPEC,
)

MAX_MOVEMENT_DEG = 2.0
MAX_VELOCITY_RAD_S = 3.0
PHYSICS_STEPS = 7

def snapshot(data):
    state = np.empty(STATE_SIZE, dtype=np.float64)

    mujoco.mj_getState(
        model,
        data,
        state,
        STATE_SPEC,
    )

    return state

def restore(data, state):
    mujoco.mj_setState(
        model,
        data,
        state,
        STATE_SPEC,
    )

    mujoco.mj_forward(model, data)

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid),
        )
        or f"geom_{int(gid)}"
    )

def collision_categories(data):
    categories = set()

    for i in range(data.ncon):
        c = data.contact[i]

        if not np.isfinite(c.dist):
            return {"NONFINITE_CONTACT"}

        if c.dist > 0:
            continue

        name1 = geom_name(c.geom1)
        name2 = geom_name(c.geom2)

        bins = [
            n for n in (name1, name2)
            if n.startswith("b386_visual_bin")
        ]

        if len(bins) != 1:
            continue

        bin_name = bins[0]
        other = (
            name2 if name1 == bin_name
            else name1
        )

        if other == "b386_object_geom":
            if bin_name.endswith("_floor"):
                categories.add("SUPPORT")
            else:
                categories.add("OBJECT_WALL")
        else:
            categories.add("ROBOT_BIN")

    return categories

def check_state(data, initial_arm):
    q = data.qpos[qids[:5]].copy()
    v = data.qvel[dids].copy()

    if not np.isfinite(data.qpos).all():
        return "NONFINITE_QPOS"

    if not np.isfinite(data.qvel).all():
        return "NONFINITE_QVEL"

    if not np.isfinite(data.ctrl).all():
        return "NONFINITE_CTRL"

    delta_deg = np.rad2deg(q - initial_arm)

    if np.any(np.abs(delta_deg) > MAX_MOVEMENT_DEG):
        return "MOVEMENT_LIMIT"

    if np.any(np.abs(v) > MAX_VELOCITY_RAD_S):
        return "VELOCITY_LIMIT"

    categories = collision_categories(data)

    if "NONFINITE_CONTACT" in categories:
        return "NONFINITE_CONTACT"

    if "ROBOT_BIN" in categories:
        return "ROBOT_BIN_COLLISION"

    if "OBJECT_WALL" in categories:
        return "OBJECT_WALL_COLLISION"

    return None

def initialize():
    mujoco.mj_resetData(model, real)
    mujoco.mj_forward(model, real)

    initial_q = real.qpos[qids].copy()

    assert converter.check_limits(initial_q).all()

    real.ctrl[
        converter.actuator_ids
    ] = initial_q

    mujoco.mj_forward(model, real)

    return snapshot(real)

def run_case(name, target_delta_deg):
    """
    两阶段执行：

    1. Shadow 全部预测通过，才允许实际仿真执行。
    2. 实际仿真逐物理步与预测轨迹比较。

    不涉及真机。
    """
    baseline = initialize()

    initial_arm = real.qpos[qids[:5]].copy()
    held_gripper = float(real.ctrl[gripper_aid])

    restore(shadow, baseline)

    # 使用真实 ACT 预测方向。
    desired_delta = (
        act_target[:5] - initial_arm
    )

    limited_delta = np.clip(
        desired_delta,
        -np.deg2rad(target_delta_deg),
        np.deg2rad(target_delta_deg),
    )

    limited_target = initial_arm + limited_delta

    full_target = np.concatenate([
        limited_target,
        [held_gripper],
    ])

    assert converter.check_limits(full_target).all()

    shadow.ctrl[arm_aids] = limited_target
    shadow.ctrl[gripper_aid] = held_gripper

    prediction = []
    rejection_reason = None

    for step in range(1, PHYSICS_STEPS + 1):
        mujoco.mj_step(model, shadow)

        reason = check_state(shadow, initial_arm)

        categories = collision_categories(shadow)

        item = {
            "step": step,
            "time_s": float(shadow.time),
            "qpos": shadow.qpos.copy().tolist(),
            "qvel": shadow.qvel.copy().tolist(),
            "categories": sorted(categories),
            "reason": reason,
        }

        prediction.append(item)

        if reason is not None:
            rejection_reason = reason
            break

    # 无论预测成功或失败，原始状态在这一阶段
    # 都必须保持不变。
    assert np.array_equal(
        snapshot(real),
        baseline,
    ), "ORIGINAL_CHANGED_DURING_PREDICTION"

    if rejection_reason is not None:
        print(
            name,
            "PREDICTION: REJECTED",
            "REASON:", rejection_reason,
            "STEP:", len(prediction),
            flush=True,
        )

        return {
            "name": name,
            "prediction_accepted": False,
            "reason": rejection_reason,
            "prediction_steps": len(prediction),
            "actual_execution_steps": 0,
            "original_state_unchanged": True,
            "prediction": prediction,
        }

    # Shadow 已完整通过，才修改实际仿真控制目标。
    real.ctrl[arm_aids] = limited_target
    real.ctrl[gripper_aid] = held_gripper

    execution = []
    max_qpos_difference = 0.0
    max_qvel_difference = 0.0
    execution_stop_reason = None

    for i in range(PHYSICS_STEPS):
        mujoco.mj_step(model, real)

        expected = prediction[i]

        actual_q = real.qpos.copy()
        actual_v = real.qvel.copy()

        expected_q = np.asarray(
            expected["qpos"],
            dtype=float,
        )

        expected_v = np.asarray(
            expected["qvel"],
            dtype=float,
        )

        q_diff = float(
            np.max(np.abs(actual_q - expected_q))
        )

        v_diff = float(
            np.max(np.abs(actual_v - expected_v))
        )

        max_qpos_difference = max(
            max_qpos_difference,
            q_diff,
        )

        max_qvel_difference = max(
            max_qvel_difference,
            v_diff,
        )

        reason = check_state(real, initial_arm)

        if q_diff > 1e-8 or v_diff > 1e-8:
            reason = "SHADOW_REAL_MISMATCH"

        execution.append({
            "step": i + 1,
            "qpos_max_difference": q_diff,
            "qvel_max_difference": v_diff,
            "reason": reason,
        })

        if reason is not None:
            execution_stop_reason = reason
            break

    print(
        name,
        "PREDICTION: ACCEPTED",
        "EXECUTED_STEPS:", len(execution),
        "MAX_QPOS_DIFF:", max_qpos_difference,
        "MAX_QVEL_DIFF:", max_qvel_difference,
        "STOP_REASON:", execution_stop_reason,
        flush=True,
    )

    return {
        "name": name,
        "prediction_accepted": True,
        "reason": execution_stop_reason,
        "prediction_steps": len(prediction),
        "actual_execution_steps": len(execution),
        "max_qpos_difference": max_qpos_difference,
        "max_qvel_difference": max_qvel_difference,
        "prediction": prediction,
        "execution": execution,
    }

print("========== B386.9.117 ==========")
print("ACT70_RECORDED_ACTION: YES")
print("ACTIVE_SCALE: 0.0")
print("PHYSICS_TIMESTEP:", model.opt.timestep)

# 第一组：已知会导致2°位移越界的目标。
unsafe = run_case(
    "UNSAFE_2DEG_TARGET",
    2.0,
)

assert unsafe["prediction_accepted"] is False
assert unsafe["reason"] == "MOVEMENT_LIMIT"
assert unsafe["actual_execution_steps"] == 0
assert unsafe["original_state_unchanged"] is True

print("UNSAFE_ACTION_REJECTED: PASS")
print("REJECTED_ACTION_NOT_EXECUTED: PASS")

# 第二组：更小的目标增量。
# 是否通过必须由完整Shadow预测决定。
conservative = run_case(
    "CONSERVATIVE_0_1DEG_TARGET",
    0.1,
)

if conservative["prediction_accepted"]:
    assert conservative["actual_execution_steps"] == (
        PHYSICS_STEPS
    )

    assert conservative["reason"] is None

    assert conservative["max_qpos_difference"] <= 1e-8
    assert conservative["max_qvel_difference"] <= 1e-8

    print("CONSERVATIVE_ACTION_EXECUTION: PASS")
    print("SHADOW_REAL_TRAJECTORY_MATCH: PASS")
else:
    assert conservative["actual_execution_steps"] == 0
    print(
        "CONSERVATIVE_ACTION_EXECUTION: BLOCKED",
        conservative["reason"],
    )

report = {
    "stage": "B386.9.117",
    "scene": str(SCENE),
    "act_sample_index": 0,
    "physics_timestep": float(model.opt.timestep),
    "prediction_steps_per_decision": PHYSICS_STEPS,
    "movement_limit_deg": MAX_MOVEMENT_DEG,
    "velocity_limit_rad_s": MAX_VELOCITY_RAD_S,
    "unsafe_case": unsafe,
    "conservative_case": conservative,
    "unsafe_action_rejected": True,
    "rejected_action_not_executed": True,
    "conservative_action_executed": bool(
        conservative["prediction_accepted"]
    ),
    "prediction_real_match_verified": bool(
        conservative["prediction_accepted"]
        and conservative["reason"] is None
    ),
    "collision_guard_scope":
        "robot_bin_and_object_wall",
    "full_collision_safety_verified": False,
    "hard_motion_safety_guaranteed": False,
    "act_visual_inference_executed": False,
    "gripper_active_control": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "shadow_execution_verification.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("SHADOW_PREEXECUTION_GATE: PASS")
print("UNSAFE_ACTION_REJECTED: PASS")
print("REJECTED_ACTION_NOT_EXECUTED: PASS")
print(
    "CONSERVATIVE_ACTION_EXECUTED:",
    conservative["prediction_accepted"],
)
print(
    "SHADOW_REAL_TRAJECTORY_MATCH:",
    report["prediction_real_match_verified"],
)
print("FULL_COLLISION_SAFETY_VERIFIED: NO")
print("HARD_MOTION_SAFETY_GUARANTEED: NO")
print("ACT_VISUAL_INFERENCE: NOT_RUN")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_117_COMPLETE")
