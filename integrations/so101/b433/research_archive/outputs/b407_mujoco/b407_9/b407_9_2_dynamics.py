import os
import sys
import json
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_9"

INIT = json.loads(
    (
        ROOT
        / "outputs/b407_mujoco/b407_6/B407_6_SAFE_INIT.json"
    ).read_text()
)

CONTRACT = json.loads(
    (OUT / "B407_9_1_REPORT.json").read_text()
)

assert CONTRACT["status"] == "PASS"
assert CONTRACT["hold_command_accepted"] is True
assert CONTRACT["hardware_deployment_allowed"] is False

model = mujoco.MjModel.from_xml_path(INIT["scene"])
data = mujoco.MjData(model)

names = CONTRACT["joint_names"]

jids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    for name in names
]

aids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )
    for name in names
]

assert len(jids) == len(aids) == 6
assert all(x >= 0 for x in jids + aids)

qids = np.asarray(
    [int(model.jnt_qposadr[j]) for j in jids],
    dtype=int,
)

mujoco.mj_resetData(model, data)

data.qpos[qids] = np.asarray(
    INIT["initial_joint_rad"],
    dtype=float,
)

obj_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert obj_jid >= 0

obj_addr = int(model.jnt_qposadr[obj_jid])

data.qpos[obj_addr:obj_addr + 7] = np.asarray(
    INIT["initial_object_qpos"],
    dtype=float,
)

mujoco.mj_forward(model, data)

assert data.ncon == 0

# B399模块
adapter_path = (
    ROOT
    / "outputs/b399_safety/b399_4/unified_action.py"
)

spec = importlib.util.spec_from_file_location(
    "b399_unified_action",
    adapter_path,
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

lower = tuple(CONTRACT["lower"])
upper = tuple(CONTRACT["upper"])

envelope = module.SafetyEnvelope(
    lower=lower,
    upper=upper,
    max_step=(5.0,) * 6,
    mode="OFFLINE_TEST_ONLY",
)

schema = module.ActionSchema(
    names=module.JOINT_NAMES,
    units=module.JOINT_UNITS,
    semantic="absolute_position",
)

def read_state():
    state = np.zeros(6)

    state[:5] = np.rad2deg(
        data.qpos[qids[:5]]
    )

    lo, hi = model.actuator_ctrlrange[aids[5]]

    state[5] = (
        100.0
        * (data.qpos[qids[5]] - lo)
        / (hi - lo)
    )

    return state

initial_state = read_state()

adapter = module.UnifiedActionAdapter(envelope)
adapter.initialize(
    "SMOLVLA",
    initial_state,
    schema,
)

# 本轮只执行B399已接受的保持命令
hold_action = adapter.validate(
    "SMOLVLA",
    initial_state.copy(),
    schema,
)

assert np.allclose(
    hold_action,
    initial_state,
)

# 控制量转换
ctrl = np.zeros(6)

ctrl[:5] = np.deg2rad(
    hold_action[:5]
)

grip_lo, grip_hi = model.actuator_ctrlrange[aids[5]]

ctrl[5] = (
    grip_lo
    + hold_action[5] / 100.0
    * (grip_hi - grip_lo)
)

for i, aid in enumerate(aids):
    lo, hi = model.actuator_ctrlrange[aid]

    assert lo <= ctrl[i] <= hi, (
        f"CTRL_OUT_OF_RANGE:{names[i]}"
    )

    data.ctrl[aid] = ctrl[i]

initial_qpos = data.qpos[qids].copy()

steps = 30
contact_counts = []
tracking_errors = []
finite = True

for step in range(steps):

    mujoco.mj_step(model, data)

    if not (
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
    ):
        finite = False
        break

    contact_counts.append(
        int(data.ncon)
    )

    tracking_errors.append(
        np.abs(
            data.qpos[qids] - ctrl
        ).tolist()
    )

final_state = read_state()

max_tracking_error = float(
    np.max(tracking_errors)
) if tracking_errors else None

max_contact = (
    max(contact_counts)
    if contact_counts
    else None
)

report = {
    "stage": "B407.9.2",
    "command_source": "B399_ACCEPTED_HOLD",
    "initial_state": initial_state.tolist(),
    "final_state": final_state.tolist(),
    "initial_qpos": initial_qpos.tolist(),
    "final_qpos": data.qpos[qids].tolist(),
    "steps_requested": steps,
    "steps_executed": len(contact_counts),
    "simulation_time": float(data.time),
    "finite": finite,
    "max_contact_count": max_contact,
    "max_tracking_error_rad": max_tracking_error,
    "physical_mapping_verified": False,
    "smolvla_action_executed": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B407_9_2_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("========== B407.9.2 FINAL ==========")
print("DYNAMICS_STEPPED:", len(contact_counts))
print("SIMULATION_TIME:", round(data.time, 6))
print("FINITE_STATE:", finite)
print("MAX_CONTACT_COUNT:", max_contact)
print("MAX_TRACKING_ERROR_RAD:", max_tracking_error)
print("INITIAL_STATE:", np.round(initial_state, 3).tolist())
print("FINAL_STATE:", np.round(final_state, 3).tolist())
print("SMOLVLA_ACTION_EXECUTED: False")
print("PHYSICAL_MAPPING_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
