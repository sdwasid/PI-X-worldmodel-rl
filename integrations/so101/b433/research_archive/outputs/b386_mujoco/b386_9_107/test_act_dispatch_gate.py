import os
import sys
import json
from pathlib import Path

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

OUT = ROOT / "b386_9_107"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / (
    "b386_9_106/act70_multiframe_report.json"
)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

sys.path.insert(
    0,
    str(ROOT / "b386_9_100")
)

from action_converter import (
    SO101ACTActionConverter,
    NAMES,
)

assert SOURCE.is_file()
assert SCENE.is_file()

report = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

assert report["stage"] == "B386.9.106"
assert report["active_scale"] == 0.0

records = report["records"]
assert len(records) == 8

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

converter = SO101ACTActionConverter(model)

print("========== B386.9.107 ACT DISPATCH GATE ==========")

print("ACT_SAMPLES:", len(records))

results = []
accepted = 0
blocked = 0

for record in records:

    index = int(record["sample_index"])

    predicted = np.asarray(
        record["predicted"],
        dtype=float,
    )

    assert predicted.shape == (6,)
    assert np.isfinite(predicted).all()

    # 每个样本从独立、确定的MuJoCo状态开始。
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    before = data.ctrl.copy()

    try:
        control = converter.convert_strict(
            predicted
        )

        assert control.shape == (6,)
        assert np.isfinite(control).all()

        # 只生成待下发目标，不执行mj_step。
        # 用临时数组验证六个执行器映射。
        candidate_ctrl = before.copy()

        candidate_ctrl[
            converter.actuator_ids
        ] = control

        assert np.isfinite(candidate_ctrl).all()

        # 严格限位通过后，仅记录目标。
        # 不向MuJoCo的data.ctrl写入。
        assert np.array_equal(
            data.ctrl,
            before,
        )

        accepted += 1

        status = "ACCEPTED"
        reason = "WITHIN_LIMITS"

        print(
            f"INDEX={index}",
            "STATUS=ACCEPTED",
        )

        result_control = control.tolist()

    except ValueError as exc:

        # 拒绝动作必须保持控制状态不变。
        assert np.array_equal(
            data.ctrl,
            before,
        )

        blocked += 1

        status = "BLOCKED"
        reason = str(exc)

        print(
            f"INDEX={index}",
            "STATUS=BLOCKED",
            "REASON=" + reason,
        )

        result_control = None

    results.append({
        "sample_index": index,
        "status": status,
        "reason": reason,
        "predicted_action": predicted.tolist(),
        "mujoco_control_target_rad":
            result_control,
        "control_state_unchanged": True,
    })

print("\n========== GATE SUMMARY ==========")

print("TOTAL:", len(records))
print("ACCEPTED:", accepted)
print("BLOCKED:", blocked)

assert accepted + blocked == 8

# 与上一阶段独立计算的越界统计核对。
assert blocked == report["total_invalid_samples"]

assert accepted == 7
assert blocked == 1

print("PREVIOUS_AUDIT_CONSISTENCY: PASS")
print("INVALID_ACTION_BLOCKED: PASS")

# 零残差激活情况下，任意候选残差
# 均不得改变基础动作。
residual = np.array(
    [0.5, -0.3, 0.2, 0.1, -0.4, 0.6]
)

for record in records:

    base = np.asarray(
        record["predicted"],
        dtype=float,
    )

    fused = converter.fuse_zero_active(
        base,
        residual,
    )

    assert np.array_equal(fused, base)

print("ZERO_ACTIVE_RESIDUAL: PASS")

output = {
    "stage": "B386.9.107",
    "source": str(SOURCE),
    "total": len(records),
    "accepted": accepted,
    "blocked": blocked,
    "records": results,
    "strict_limit_gate": True,
    "blocked_action_does_not_modify_control": True,
    "zero_active_residual": True,
    "gripper_mapping_physically_verified": False,
    "mujoco_physics_executed": False,
    "closed_loop_verified": False,
    "ppo_training_ready": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "act_dispatch_gate_report.json"

path.write_text(
    json.dumps(
        output,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("ACT70_REAL_ACTION_GATE: PASS")
print("STRICT_LIMIT_VALIDATION: PASS")
print("INVALID_ACTION_BLOCKED: PASS")
print("BLOCKED_ACTION_CONTROL_UNCHANGED: PASS")
print("ZERO_ACTIVE_RESIDUAL: PASS")
print("ACT_MUJOCO_CLOSED_LOOP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("MUJOCO_PHYSICS_EXECUTED: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT:", path)
print("B386_9_107_COMPLETE")
