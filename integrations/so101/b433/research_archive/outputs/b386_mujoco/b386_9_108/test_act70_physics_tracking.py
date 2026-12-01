import os
import sys
import json
import csv
from pathlib import Path
from collections import Counter

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_108"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / (
    "b386_9_107/act_dispatch_gate_report.json"
)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

assert SOURCE.is_file()
assert SCENE.is_file()

sys.path.insert(
    0,
    str(ROOT / "b386_9_100")
)

from action_converter import SO101ACTActionConverter, NAMES

gate_report = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

assert gate_report["stage"] == "B386.9.107"
assert gate_report["active_scale"] == 0.0

records = gate_report["records"]

# 本轮固定使用第0号已通过门控的真实ACT动作。
selected = next(
    r for r in records
    if r["sample_index"] == 0
)

assert selected["status"] == "ACCEPTED"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

converter = SO101ACTActionConverter(model)

predicted = np.asarray(
    selected["predicted_action"],
    dtype=float,
)

assert predicted.shape == (6,)
assert np.isfinite(predicted).all()

target = converter.convert_strict(predicted)

print("========== B386.9.108 ==========", flush=True)

print("SAMPLE_INDEX:", selected["sample_index"], flush=True)
print("ACT_ACTION:", np.round(predicted, 5).tolist(), flush=True)
print(
    "MUJOCO_TARGET_RAD:",
    np.round(target, 6).tolist(),
    flush=True,
)

# 确保本次场景只存在已知的六个执行器。
assert model.nu == 6, (
    f"UNEXPECTED_ACTUATOR_COUNT: {model.nu}"
)

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

arm_aids = converter.actuator_ids[:5]
gripper_aid = converter.actuator_ids[5]

joint_ids = []

for name in NAMES:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    assert jid >= 0
    joint_ids.append(jid)

qpos_ids = np.asarray([
    int(model.jnt_qposadr[jid])
    for jid in joint_ids
], dtype=int)

initial_q = data.qpos[qpos_ids].copy()

assert np.isfinite(initial_q).all()

# 不改变初始关节位置，仅将初始控制目标
# 设置为当前关节位置。
# 若初始位置超出执行器范围则拒绝。
initial_valid = converter.check_limits(initial_q)

if not initial_valid.all():
    raise RuntimeError(
        "INITIAL_JOINT_POSITION_OUT_OF_CTRL_RANGE: "
        + str(initial_valid.tolist())
    )

data.ctrl[
    converter.actuator_ids
] = initial_q

start_ctrl = data.ctrl[arm_aids].copy()
start_gripper = float(data.ctrl[gripper_aid])

print(
    "INITIAL_JOINT_DEG:",
    np.round(np.rad2deg(initial_q), 4).tolist(),
    flush=True,
)

print(
    "START_ARM_CTRL_DEG:",
    np.round(np.rad2deg(start_ctrl), 4).tolist(),
    flush=True,
)

print(
    "TARGET_ARM_CTRL_DEG:",
    np.round(np.rad2deg(target[:5]), 4).tolist(),
    flush=True,
)

print(
    "GRIPPER_HELD_RAD:",
    round(start_gripper, 6),
    flush=True,
)

print(
    "GRIPPER_ACT_CANDIDATE_NOT_EXECUTED:",
    round(float(target[5]), 6),
    flush=True,
)

# 仅做一个ACT目标的开环跟踪诊断。
# 将目标分成60段，每段执行7个MuJoCo物理步。
# 注意这不是动力学安全认证。
INTERPOLATION_STEPS = 60
PHYSICS_SUBSTEPS = 7

trace = []
category_steps = Counter()
category_samples = Counter()
max_penetration = Counter()

max_abs_joint_error_deg = np.zeros(5)
max_abs_qvel = 0.0

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid),
        )
        or f"geom_{int(gid)}"
    )

def check_contacts():
    categories = set()

    for i in range(data.ncon):
        contact = data.contact[i]

        if not np.isfinite(contact.dist):
            raise RuntimeError("NONFINITE_CONTACT_DISTANCE")

        if contact.dist > 0:
            continue

        n1 = geom_name(contact.geom1)
        n2 = geom_name(contact.geom2)

        bins = [
            name for name in (n1, n2)
            if name.startswith("b386_visual_bin")
        ]

        if len(bins) != 1:
            continue

        bin_name = bins[0]
        other = n2 if n1 == bin_name else n1

        if other == "b386_object_geom":
            category = (
                "SUPPORT"
                if bin_name.endswith("_floor")
                else "OBJECT_WALL"
            )
        else:
            category = "ROBOT_BIN"

        categories.add(category)
        category_samples[category] += 1

        penetration = max(
            0.0,
            -float(contact.dist) * 1000.0,
        )

        max_penetration[category] = max(
            max_penetration[category],
            penetration,
        )

    for category in categories:
        category_steps[category] += 1

print("\n========== PHYSICS TRACKING ==========", flush=True)

for step in range(1, INTERPOLATION_STEPS + 1):
    fraction = step / INTERPOLATION_STEPS

    arm_ctrl = (
        start_ctrl
        + fraction * (target[:5] - start_ctrl)
    )

    # 每次写入前重新验证六维目标。
    full_target = np.concatenate((
        arm_ctrl,
        [start_gripper],
    ))

    if not converter.check_limits(full_target).all():
        raise RuntimeError(
            "INTERPOLATED_TARGET_OUT_OF_RANGE"
        )

    data.ctrl[arm_aids] = arm_ctrl
    data.ctrl[gripper_aid] = start_gripper

    for _ in range(PHYSICS_SUBSTEPS):
        mujoco.mj_step(model, data)

        if not np.isfinite(data.qpos).all():
            raise RuntimeError("NONFINITE_QPOS")

        if not np.isfinite(data.qvel).all():
            raise RuntimeError("NONFINITE_QVEL")

        if not np.isfinite(data.ctrl).all():
            raise RuntimeError("NONFINITE_CTRL")

        max_abs_qvel = max(
            max_abs_qvel,
            float(np.max(np.abs(data.qvel))),
        )

        check_contacts()

    actual = data.qpos[qpos_ids[:5]].copy()

    error_deg = np.rad2deg(
        arm_ctrl - actual
    )

    max_abs_joint_error_deg = np.maximum(
        max_abs_joint_error_deg,
        np.abs(error_deg),
    )

    trace.append({
        "interpolation_step": step,
        "physics_time_s": float(data.time),
        "target_deg": np.rad2deg(
            arm_ctrl
        ).tolist(),
        "actual_deg": np.rad2deg(
            actual
        ).tolist(),
        "error_deg": error_deg.tolist(),
    })

    if step % 10 == 0 or step == 1:
        print(
            "STEP:",
            step,
            "/",
            INTERPOLATION_STEPS,
            "MAX_ABS_TRACKING_ERROR_DEG:",
            round(
                float(np.max(np.abs(error_deg))),
                5,
            ),
            flush=True,
        )

final_actual = data.qpos[qpos_ids[:5]].copy()

final_error = np.rad2deg(
    target[:5] - final_actual
)

assert np.isfinite(final_error).all()

assert data.time > 0

assert np.isclose(
    data.ctrl[gripper_aid],
    start_gripper,
)

print("\n========== TRACKING RESULT ==========", flush=True)

for i, name in enumerate(NAMES[:5]):
    print(
        name,
        "TARGET_DEG:",
        round(float(np.rad2deg(target[i])), 5),
        "ACTUAL_DEG:",
        round(float(np.rad2deg(final_actual[i])), 5),
        "FINAL_ERROR_DEG:",
        round(float(final_error[i]), 5),
        "MAX_ABS_ERROR_DEG:",
        round(float(max_abs_joint_error_deg[i]), 5),
        flush=True,
    )

print(
    "MAX_ABS_QVEL_RAD_S:",
    round(max_abs_qvel, 6),
    flush=True,
)

print("\n========== COLLISION SUMMARY ==========", flush=True)

for category in (
    "SUPPORT",
    "OBJECT_WALL",
    "ROBOT_BIN",
):
    print(
        category,
        "CONTACT_STEPS:",
        category_steps[category],
        "CONTACT_SAMPLES:",
        category_samples[category],
        "MAX_PENETRATION_MM:",
        round(float(max_penetration[category]), 6),
        flush=True,
    )

csv_path = OUT / "act70_physics_tracking.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(trace[0].keys()),
    )
    writer.writeheader()
    writer.writerows(trace)

report = {
    "stage": "B386.9.108",
    "sample_index": 0,
    "source_gate_report": str(SOURCE),
    "scene": str(SCENE),
    "actual_act_inference_during_sim": False,
    "recorded_act_prediction_used": True,
    "act_action": predicted.tolist(),
    "mujoco_target_rad": target.tolist(),
    "initial_joint_rad": initial_q.tolist(),
    "final_joint_rad": data.qpos[qpos_ids].tolist(),
    "final_arm_error_deg": final_error.tolist(),
    "max_abs_arm_error_deg":
        max_abs_joint_error_deg.tolist(),
    "max_abs_qvel_rad_s": max_abs_qvel,
    "physics_steps":
        INTERPOLATION_STEPS * PHYSICS_SUBSTEPS,
    "collision_category_steps": dict(category_steps),
    "collision_category_samples": dict(category_samples),
    "max_penetration_mm": dict(max_penetration),
    "gripper_held_constant": True,
    "gripper_mapping_physically_verified": False,
    "task_success_verified": False,
    "simulator_visual_closed_loop": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

report_path = OUT / "act70_physics_tracking_report.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========", flush=True)
print("REAL_ACT70_ACTION_USED: YES", flush=True)
print("STRICT_LIMIT_GATE: PASS", flush=True)
print("MUJOCO_PHYSICS_EXECUTED: YES", flush=True)
print("JOINT_TRACKING_LOGGED: YES", flush=True)
print("COLLISION_CONTACTS_LOGGED: YES", flush=True)
print("GRIPPER_ACTIVE_CONTROL: NO", flush=True)
print("ACT_VISUAL_CLOSED_LOOP: NO", flush=True)
print("TASK_SUCCESS_VERIFIED: NO", flush=True)
print("PPO_TRAINING_READY: NO", flush=True)
print("PPO_TRAINING: NO", flush=True)
print("REAL_ROBOT_CONNECTION: NO", flush=True)
print("TORQUE_ENABLE: NO", flush=True)
print("ACTIVE_SCALE: 0.0", flush=True)
print("REPORT:", report_path, flush=True)
print("CSV:", csv_path, flush=True)
print("B386_9_108_COMPLETE", flush=True)
