import os
import sys
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b400_mujoco/b400_3"

sys.path.insert(
    0,
    str(ROOT / "outputs/b399_safety/b399_4")
)

from unified_action import (
    JOINT_NAMES,
    JOINT_UNITS,
    ActionSchema,
    SafetyEnvelope,
    UnifiedActionAdapter,
    SafetyReject,
)

SCENE = (
    ROOT
    / "outputs/b386_mujoco/b386_9_84"
    / "scene_v15_shifted_wall"
    / "scene_b388_1_gap50.xml"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert model.nu == 6

schema = ActionSchema(
    names=JOINT_NAMES,
    units=JOINT_UNITS,
)

# B399.4离线测试边界，不是真机限位。
envelope = SafetyEnvelope(
    lower=(-100.0,) * 5 + (0.0,),
    upper=(100.0,) * 6,
    max_step=(5.0,) * 6,
)

guard = UnifiedActionAdapter(envelope)

GRIPPER_PLACEHOLDER = 50.0

def measured_state():

    arm_deg = np.rad2deg(
        data.qpos[:5]
    )

    return np.concatenate([
        arm_deg,
        [GRIPPER_PLACEHOLDER],
    ])


def safe_target(action):

    action = np.asarray(
        action,
        dtype=np.float64,
    )

    validated = guard.validate(
        "ACT",
        action,
        schema,
    )

    if not np.isclose(
        validated[5],
        GRIPPER_PLACEHOLDER,
        atol=1e-9,
        rtol=0.0,
    ):
        guard._latch(
            "GRIPPER_MAPPING_UNVERIFIED"
        )

    candidate = data.ctrl.copy()
    candidate[:5] = np.deg2rad(
        validated[:5]
    )

    lower = model.actuator_ctrlrange[:, 0]
    upper = model.actuator_ctrlrange[:, 1]

    if not np.isfinite(candidate).all():
        guard._latch(
            "NONFINITE_MUJOCO_CTRL"
        )

    if np.any(candidate < lower):
        guard._latch(
            "MUJOCO_LOWER_LIMIT"
        )

    if np.any(candidate > upper):
        guard._latch(
            "MUJOCO_UPPER_LIMIT"
        )

    # 所有检查完成后，才提交控制目标。
    data.ctrl[:] = candidate


print("========== B400.3 INITIALIZATION ==========")

mujoco.mj_forward(model, data)

initial_state = measured_state()

guard.initialize(
    "ACT",
    initial_state,
    schema,
)

print("INITIAL_STATE:", initial_state.tolist())
print("INITIAL_CTRL:", data.ctrl.tolist())

print()
print("========== B400.3 OFFLINE LOOP ==========")

records = []

success = True

try:

    for step in range(20):

        state_before = measured_state()

        guard.update_measured_state(
            state_before
        )

        # 小幅度仿真专用目标。
        # 不使用真实ACT/SmolVLA推理结果。
        target = state_before.copy()

        target[0] = 1.0
        target[1] = 1.0

        safe_target(target)

        # 只推进内存中的MuJoCo仿真。
        mujoco.mj_step(model, data)

        state_after = measured_state()

        if not np.isfinite(
            state_after
        ).all():
            raise RuntimeError(
                "NONFINITE_SIMULATION_STATE"
            )

        records.append({
            "step": step + 1,
            "before": state_before.tolist(),
            "target": target.tolist(),
            "after": state_after.tolist(),
            "ctrl": data.ctrl.tolist(),
        })

    print("SIMULATION_STEPS:", len(records))
    print("STATE_FEEDBACK: PASS")

except Exception as e:

    success = False

    print("LOOP_ERROR:", repr(e))


print()
print("========== B400.3 SAFETY REJECTION ==========")

reject_pass = False
latch_pass = False
ctrl_unchanged = False

if success:

    guard.update_measured_state(
        measured_state()
    )

    before = data.ctrl.copy()

    bad = measured_state()
    bad[0] += 20.0

    try:

        safe_target(bad)

        print("REJECTION: FAIL")

    except SafetyReject as e:

        reject_pass = True
        latch_pass = bool(
            guard.latched
        )

        ctrl_unchanged = bool(
            np.array_equal(
                before,
                data.ctrl,
            )
        )

        print(
            "REJECTION: PASS",
            str(e),
        )

print("LATCH:", latch_pass)
print("CTRL_UNCHANGED:", ctrl_unchanged)

print()
print("========== B400.3 FINAL ==========")

passed = all([
    success,
    len(records) == 20,
    reject_pass,
    latch_pass,
    ctrl_unchanged,
])

report = {
    "stage": "B400.3",
    "offline_closed_loop_pass": passed,
    "simulation_steps": len(records),
    "state_feedback_verified": success,
    "safety_rejection_verified": reject_pass,
    "safety_latch_verified": latch_pass,
    "rejected_ctrl_unchanged": ctrl_unchanged,
    "gripper_mapping_verified": False,
    "gripper_state_is_placeholder": True,
    "act_smolvla_inference_executed": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
    "records": records,
}

path = OUT / "B400_3_FINAL_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("OFFLINE_CLOSED_LOOP_PASS:", passed)
print("SIMULATION_STEPS:", len(records))
print("STATE_FEEDBACK_VERIFIED:", success)
print("SAFETY_REJECTION_VERIFIED:", reject_pass)
print("SAFETY_LATCH_VERIFIED:", latch_pass)
print("REJECTED_CTRL_UNCHANGED:", ctrl_unchanged)
print("GRIPPER_MAPPING_VERIFIED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)

assert passed, "B400_3_FAILED"
