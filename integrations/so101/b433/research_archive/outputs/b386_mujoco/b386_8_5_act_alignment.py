
import os
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

sys.path.insert(0, str(OUT))

from b386_act_ppo_joint_env import B386ACTPPOEnv

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

assert SCENE.is_file()

print("========== B386.8.5 ACT ALIGNMENT ==========")

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

FIXED = [
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
]

MOVING = [
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
]

def find_id(model, kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    assert result >= 0, f"NOT_FOUND: {name}"
    return int(result)


def geometry_setup(model):
    fids = [
        find_id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in FIXED
    ]

    mids = [
        find_id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in MOVING
    ]

    jids = [
        find_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in JOINTS
    ]

    qids = np.asarray(
        [int(model.jnt_qposadr[j]) for j in jids]
    )

    return fids, mids, jids, qids


def tip_state(model, data, fids, mids):
    fixed = np.asarray([
        data.geom_xpos[i].copy()
        for i in fids
    ])

    moving = np.asarray([
        data.geom_xpos[i].copy()
        for i in mids
    ])

    fc = fixed.mean(axis=0)
    mc = moving.mean(axis=0)

    center = (fc + mc) / 2

    vector = mc - fc
    gap = float(np.linalg.norm(vector))

    axis = vector / max(gap, 1e-12)

    return center, gap, axis


# ============================================
# 1. 复现 B386.8.4 的成功抓取参考姿态
#    仅计算运动学，不重复抓取实验。
# ============================================

ref_model = mujoco.MjModel.from_xml_path(str(SCENE))
ref_data = mujoco.MjData(ref_model)

rf, rm, rj, rq = geometry_setup(ref_model)

TARGET = np.array([0.30, 0.06, 0.12])
OPEN_RAD = 0.75
CLOSED_REFERENCE_RAD = 0.3482

mujoco.mj_resetData(ref_model, ref_data)

ref_data.qpos[rq[5]] = OPEN_RAD
mujoco.mj_forward(ref_model, ref_data)

q = ref_data.qpos[rq[:5]].copy()

for iteration in range(160):
    ref_data.qpos[rq[:5]] = q
    ref_data.qpos[rq[5]] = OPEN_RAD

    mujoco.mj_forward(ref_model, ref_data)

    pos, _, _ = tip_state(
        ref_model, ref_data, rf, rm
    )

    error = TARGET - pos

    if np.linalg.norm(error) < 0.003:
        break

    jac = np.zeros((3, 5))

    for j in range(5):
        old = q[j]

        ref_data.qpos[rq[j]] = old + 1e-4
        mujoco.mj_forward(ref_model, ref_data)

        p2, _, _ = tip_state(
            ref_model, ref_data, rf, rm
        )

        jac[:, j] = (p2 - pos) / 1e-4

        ref_data.qpos[rq[j]] = old

    damping = 0.03

    dq = jac.T @ np.linalg.solve(
        jac @ jac.T + damping**2 * np.eye(3),
        error,
    )

    q += np.clip(dq, -0.04, 0.04)

    for j in range(5):
        if ref_model.jnt_limited[rj[j]]:
            lo, hi = ref_model.jnt_range[rj[j]]
            q[j] = np.clip(q[j], lo, hi)

ref_q = q.copy()

ref_data.qpos[rq[:5]] = ref_q
ref_data.qpos[rq[5]] = OPEN_RAD

mujoco.mj_forward(ref_model, ref_data)

ref_open_center, ref_open_gap, ref_open_axis = (
    tip_state(ref_model, ref_data, rf, rm)
)

ref_data.qpos[rq[5]] = CLOSED_REFERENCE_RAD
mujoco.mj_forward(ref_model, ref_data)

ref_closed_center, ref_closed_gap, ref_closed_axis = (
    tip_state(ref_model, ref_data, rf, rm)
)

ref_error = float(
    np.linalg.norm(ref_open_center - TARGET)
)

print("\n===== REFERENCE GRASP POSE =====")
print("REFERENCE_SOURCE: B386.8.4 IK SETUP")
print("REFERENCE_TARGET_XYZ:", TARGET.tolist())
print("REFERENCE_IK_ERROR_M:", ref_error)
print("REFERENCE_ARM_JOINT_RAD:", ref_q.tolist())
print("REFERENCE_OPEN_TIP_XYZ:", ref_open_center.tolist())
print("REFERENCE_OPEN_GAP_M:", ref_open_gap)
print("REFERENCE_CLOSED_GAP_M:", ref_closed_gap)

assert ref_error <= 0.02, (
    "REFERENCE_ALIGNMENT_FAILED"
)

# ============================================
# 2. 创建 ACT-only 环境
# ============================================

env = B386ACTPPOEnv(max_steps=30)

try:
    model = env.model
    data = env.data

    af, am, aj, aq = geometry_setup(model)

    object_joint = find_id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint",
    )

    object_body = int(
        model.jnt_bodyid[object_joint]
    )

    oq = int(model.jnt_qposadr[object_joint])
    ov = int(model.jnt_dofadr[object_joint])

    obs, _ = env.reset(seed=42)

    # 与成功夹持实验使用同一区域的方块位置。
    # 方块保持自由状态，受重力和完整碰撞约束。
    data.qpos[oq:oq+3] = [
        ref_open_center[0],
        ref_open_center[1],
        0.125,
    ]

    data.qpos[oq+3:oq+7] = [
        1.0, 0.0, 0.0, 0.0
    ]

    data.qvel[ov:ov+6] = 0.0

    mujoco.mj_forward(model, data)

    for _ in range(100):
        mujoco.mj_step(model, data)

    env.step_count = 0
    env.ever_lifted = False
    env.stable_count = 0
    env.act_policy.reset()

    object_initial = (
        data.xpos[object_body].copy()
    )

    print("\n===== ACT SCENE =====")
    print("OBJECT_XYZ:", object_initial.tolist())
    print("ACT_POLICY: FROZEN")
    print("PPO_RESIDUAL: ZERO")
    print("CONTROL_STEPS: 30")

    zero = np.zeros(6, dtype=np.float32)

    records = []

    # ========================================
    # 3. ACT 推理与参考姿态对比
    # ========================================

    print("\n===== ACT TRAJECTORY =====")

    for step in range(30):
        obs, reward, terminated, truncated, info = (
            env.step(zero)
        )

        center, gap, axis = tip_state(
            model, data, af, am
        )

        q_now = data.qpos[aq].copy()
        ctrl = data.ctrl[env.actuator_ids].copy()
        act = np.asarray(env.last_act_action).copy()

        object_xyz = data.xpos[object_body].copy()

        position_error = float(
            np.linalg.norm(
                center - ref_closed_center
            )
        )

        object_error = float(
            np.linalg.norm(
                center - object_xyz
            )
        )

        joint_error = np.rad2deg(
            q_now[:5] - ref_q
        )

        axis_dot = float(
            np.clip(
                np.dot(axis, ref_closed_axis),
                -1.0,
                1.0,
            )
        )

        axis_error_deg = float(
            np.degrees(np.arccos(axis_dot))
        )

        gap_error = float(
            abs(gap - ref_closed_gap)
        )

        record = {
            "step": step + 1,
            "tip_xyz": center.tolist(),
            "object_xyz": object_xyz.tolist(),
            "tip_gap_m": float(gap),
            "gripper_joint_rad": float(q_now[5]),
            "gripper_ctrl_rad": float(ctrl[5]),
            "act_gripper_value": float(act[5]),
            "position_error_m": position_error,
            "object_distance_m": object_error,
            "joint_error_deg": joint_error.tolist(),
            "axis_error_deg": axis_error_deg,
            "gap_error_m": gap_error,
            "reward": float(reward),
            "dual_contact": bool(
                info["dual_contact"]
            ),
            "lifted": bool(
                info["ever_lifted"]
            ),
            "success": bool(
                info["success"]
            ),
        }

        records.append(record)

        if step == 0 or (step + 1) % 5 == 0:
            print(
                f"STEP={step+1:02d}",
                f"POS_ERR={position_error:.5f}",
                f"OBJ_DIST={object_error:.5f}",
                f"GAP={gap:.5f}",
                f"AXIS_ERR_DEG={axis_error_deg:.2f}",
                f"ACT_GRIPPER={act[5]:.2f}",
                f"CONTACT={info['dual_contact']}",
            )

        if terminated or truncated:
            break

    # ========================================
    # 4. 自动分析 ACT 最接近抓取姿态的点
    # ========================================

    best_position = min(
        records,
        key=lambda r: r["position_error_m"]
    )

    best_object = min(
        records,
        key=lambda r: r["object_distance_m"]
    )

    best_gap = min(
        records,
        key=lambda r: r["gap_error_m"]
    )

    final = records[-1]

    print("\n========== B386.8.5 ALIGNMENT REPORT ==========")

    print(
        "REFERENCE_IK_ERROR_M:",
        ref_error,
    )

    print(
        "BEST_POSITION_STEP:",
        best_position["step"],
    )

    print(
        "BEST_POSITION_ERROR_M:",
        best_position["position_error_m"],
    )

    print(
        "BEST_OBJECT_STEP:",
        best_object["step"],
    )

    print(
        "BEST_OBJECT_DISTANCE_M:",
        best_object["object_distance_m"],
    )

    print(
        "BEST_GAP_STEP:",
        best_gap["step"],
    )

    print(
        "BEST_GAP_ERROR_M:",
        best_gap["gap_error_m"],
    )

    print(
        "BEST_POSITION_AXIS_ERROR_DEG:",
        best_position["axis_error_deg"],
    )

    print(
        "BEST_POSITION_JOINT_ERROR_DEG:",
        best_position["joint_error_deg"],
    )

    print(
        "FINAL_POSITION_ERROR_M:",
        final["position_error_m"],
    )

    print(
        "FINAL_OBJECT_DISTANCE_M:",
        final["object_distance_m"],
    )

    print(
        "FINAL_TIP_GAP_M:",
        final["tip_gap_m"],
    )

    print(
        "ANY_DUAL_CONTACT:",
        any(r["dual_contact"] for r in records),
    )

    print(
        "ANY_LIFT:",
        any(r["lifted"] for r in records),
    )

    print(
        "ANY_SUCCESS:",
        any(r["success"] for r in records),
    )

    # ========================================
    # 5. 保存完整诊断结果
    # ========================================

    report = {
        "stage": "B386.8.5",
        "simulation_only": True,
        "active_scale": 0.0,
        "reference_type": (
            "B386.8.4 IK grasp setup; "
            "not a learned ACT trajectory"
        ),
        "reference_target_xyz": TARGET.tolist(),
        "reference_arm_qrad": ref_q.tolist(),
        "reference_open_tip_xyz": (
            ref_open_center.tolist()
        ),
        "reference_closed_tip_xyz": (
            ref_closed_center.tolist()
        ),
        "reference_open_gap_m": ref_open_gap,
        "reference_closed_gap_m": ref_closed_gap,
        "reference_ik_error_m": ref_error,
        "initial_object_xyz": object_initial.tolist(),
        "best_position_step": best_position["step"],
        "best_position_error_m": (
            best_position["position_error_m"]
        ),
        "best_object_step": best_object["step"],
        "best_object_distance_m": (
            best_object["object_distance_m"]
        ),
        "best_gap_step": best_gap["step"],
        "best_gap_error_m": best_gap["gap_error_m"],
        "records": records,
        "act_grasp_success_verified": False,
        "ppo_improvement_verified": False,
    }

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        OUT / f"b386_8_5_alignment_{stamp}.json"
    )

    with report_path.open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nREPORT_SAVED:", report_path)

    print("\n===== SAFETY =====")
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("SIMULATION_ONLY: YES")
    print("PPO_TRAINING: NO")
    print("ACT_TRAINING: NO")
    print("REAL_ROBOT_CONNECTION: NOT_REQUESTED")
    print("TORQUE_ENABLE: NOT_REQUESTED")

    print("\nB386_8_5_ALIGNMENT_AUDIT_COMPLETE")

finally:
    env.close()
