import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_9"

prediction = json.loads(
    (
        ROOT
        / "outputs/b407_mujoco/b407_8/B407_8_2_REPORT.json"
    ).read_text()
)

distribution = json.loads(
    (
        ROOT
        / "outputs/b407_mujoco/b407_8/B407_8_6_REPORT.json"
    ).read_text()
)

contract = json.loads(
    (OUT / "B407_9_1_REPORT.json").read_text()
)

contacts = json.loads(
    (OUT / "B407_9_3_REPORT.json").read_text()
)

assert contract["status"] == "PASS"
assert contacts["steps"] == 30

action = np.asarray(
    prediction["predicted_action"],
    dtype=float,
)

sim_state = np.asarray(
    contract["initial_state"],
    dtype=float,
)

real_median = np.asarray(
    distribution["initial_state_median"],
    dtype=float,
)

real_p05 = np.asarray(
    distribution["initial_state_p05"],
    dtype=float,
)

real_p95 = np.asarray(
    distribution["initial_state_p95"],
    dtype=float,
)

max_step = np.asarray(
    contract["max_step"],
    dtype=float,
)

lower = np.asarray(
    contract["lower"],
    dtype=float,
)

upper = np.asarray(
    contract["upper"],
    dtype=float,
)

assert all(
    x.shape == (6,)
    for x in (
        action,
        sim_state,
        real_median,
        real_p05,
        real_p95,
        max_step,
        lower,
        upper,
    )
)

assert np.isfinite(action).all()

names = contract["joint_names"]

sim_delta = np.abs(action - sim_state)

real_delta = np.abs(action - real_median)

sim_step_pass = sim_delta <= max_step
real_step_pass = real_delta <= max_step

action_limit_pass = (
    (action >= lower)
    & (action <= upper)
)

# 这是离线数学比较，不调用B399验证器。
# 真实中位数不是产生该动作时的输入状态，
# 因此real_step_pass不能视为B399验收结果。

print("========== B407.9.4 ACTION FEASIBILITY ==========")

for i, name in enumerate(names):
    print(
        f"{name:16s}",
        f"SIM_DELTA={sim_delta[i]:7.3f}",
        f"REAL_MEDIAN_DELTA={real_delta[i]:7.3f}",
        f"STEP_LIMIT={max_step[i]:.1f}",
        f"SIM_PASS={bool(sim_step_pass[i])}",
        f"MEDIAN_PASS={bool(real_step_pass[i])}",
        f"ACTION_LIMIT_PASS={bool(action_limit_pass[i])}",
    )

report = {
    "stage": "B407.9.4",
    "prediction_source": "B407.8.2",
    "predicted_action": action.tolist(),
    "simulation_initial_state": sim_state.tolist(),
    "real_initial_state_median": real_median.tolist(),
    "real_initial_state_p05": real_p05.tolist(),
    "real_initial_state_p95": real_p95.tolist(),
    "simulation_step_pass": sim_step_pass.tolist(),
    "real_median_step_pass": real_step_pass.tolist(),
    "action_limit_pass": action_limit_pass.tolist(),
    "simulation_all_step_pass": bool(sim_step_pass.all()),
    "real_median_all_step_pass": bool(real_step_pass.all()),
    "all_action_limits_pass": bool(action_limit_pass.all()),
    "real_median_is_model_input": False,
    "adapter_runtime_invoked": False,
    "smolvla_reinference_performed": False,
    "simulation_stepped": False,
    "physical_mapping_verified": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B407_9_4_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print()
print("========== B407.9.4 FINAL ==========")
print(
    "SIMULATION_ALL_STEP_PASS:",
    bool(sim_step_pass.all()),
)
print(
    "REAL_MEDIAN_ALL_STEP_PASS:",
    bool(real_step_pass.all()),
)
print(
    "ALL_ACTION_LIMITS_PASS:",
    bool(action_limit_pass.all()),
)
print("ADAPTER_RUNTIME_INVOKED: False")
print("SMOLVLA_REINFERENCE_PERFORMED: False")
print("SIMULATION_STEPPED: False")
print("PHYSICAL_MAPPING_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
