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
OUT.mkdir(parents=True, exist_ok=True)

INIT = ROOT / (
    "outputs/b407_mujoco/b407_6/"
    "B407_6_SAFE_INIT.json"
)

PRED = ROOT / (
    "outputs/b407_mujoco/b407_8/"
    "B407_8_2_REPORT.json"
)

ADAPTER = ROOT / (
    "outputs/b399_safety/b399_4/"
    "unified_action.py"
)

assert INIT.is_file()
assert PRED.is_file()
assert ADAPTER.is_file()

init = json.loads(INIT.read_text())
pred = json.loads(PRED.read_text())

assert init["simulation_only"] is True
assert init["hardware_deployment_allowed"] is False
assert init["strict_collision_free"] is True

assert pred["inference_success"] is True
assert pred["adapter_result"] == "REJECTED"

model = mujoco.MjModel.from_xml_path(init["scene"])
data = mujoco.MjData(model)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = []
aids = []

for name in names:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )

    assert jid >= 0, f"JOINT_MISSING:{name}"
    assert aid >= 0, f"ACTUATOR_MISSING:{name}"

    assert int(model.actuator_trnid[aid, 0]) == jid
    assert bool(model.actuator_ctrllimited[aid])

    jids.append(jid)
    aids.append(aid)

qids = np.asarray(
    [int(model.jnt_qposadr[j]) for j in jids],
    dtype=int,
)

mujoco.mj_resetData(model, data)

data.qpos[qids] = np.asarray(
    init["initial_joint_rad"],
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
    init["initial_object_qpos"],
    dtype=float,
)

mujoco.mj_forward(model, data)

assert data.ncon == 0, "INITIAL_COLLISION"

# 检查关节范围和执行器控制范围。
lower = np.zeros(6)
upper = np.zeros(6)

for i in range(5):
    jlo, jhi = model.jnt_range[jids[i]]
    alo, ahi = model.actuator_ctrlrange[aids[i]]

    lower[i] = np.rad2deg(max(jlo, alo))
    upper[i] = np.rad2deg(min(jhi, ahi))

lower[5] = 0.0
upper[5] = 100.0

assert np.all(lower < upper)

grip_lo, grip_hi = model.actuator_ctrlrange[aids[5]]

assert grip_hi > grip_lo

state = np.zeros(6)
state[:5] = np.rad2deg(data.qpos[qids[:5]])
state[5] = (
    100.0
    * (data.qpos[qids[5]] - grip_lo)
    / (grip_hi - grip_lo)
)

assert np.isfinite(state).all()

spec = importlib.util.spec_from_file_location(
    "b399_unified_action",
    ADAPTER,
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

envelope = module.SafetyEnvelope(
    lower=tuple(lower),
    upper=tuple(upper),
    max_step=(5.0,) * 6,
    mode="OFFLINE_TEST_ONLY",
)

schema = module.ActionSchema(
    names=module.JOINT_NAMES,
    units=module.JOINT_UNITS,
    semantic="absolute_position",
)

adapter = module.UnifiedActionAdapter(envelope)
adapter.initialize("SMOLVLA", state, schema)

# 检查B399是否接受当前状态保持命令。
hold = adapter.validate(
    "SMOLVLA",
    state.copy(),
    schema,
)

assert np.allclose(hold, state)

# 读取之前的真实SmolVLA预测，不重新推理。
action = np.asarray(
    pred["predicted_action"],
    dtype=float,
)

assert action.shape == (6,)

# 真实预测必须仍然由B399拒绝。
adapter.reset()
adapter.initialize("SMOLVLA", state, schema)

reject_reason = None

try:
    adapter.validate("SMOLVLA", action, schema)
except module.SafetyReject as exc:
    reject_reason = str(exc)

assert reject_reason == "STEP_LIMIT", (
    f"UNEXPECTED_REJECTION:{reject_reason}"
)

assert adapter.latched is True

report = {
    "stage": "B407.9.1",
    "scene": init["scene"],
    "joint_names": names,
    "initial_state": state.tolist(),
    "lower": lower.tolist(),
    "upper": upper.tolist(),
    "max_step": [5.0] * 6,
    "hold_command_accepted": True,
    "smolvla_action_rejected": True,
    "reject_reason": reject_reason,
    "adapter_latched": bool(adapter.latched),
    "physical_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
    "status": "PASS",
}

path = OUT / "B407_9_1_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("========== B407.9.1 FINAL ==========")
print("CONTROL_CONTRACT: PASS")
print("INITIAL_COLLISION_FREE: True")
print("B399_HOLD_COMMAND: ACCEPTED")
print("SMOLVLA_ACTION: REJECTED")
print("REJECT_REASON:", reject_reason)
print("SAFETY_LATCH: True")
print("PHYSICAL_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
