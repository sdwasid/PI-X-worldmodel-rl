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
OUT = ROOT / "outputs/b407_mujoco/b407_10"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. Load verified offline artifacts
# ============================================================

init = json.loads(
    (
        ROOT
        / "outputs/b407_mujoco/b407_6/B407_6_SAFE_INIT.json"
    ).read_text()
)

contract = json.loads(
    (
        ROOT
        / "outputs/b407_mujoco/b407_9/B407_9_1_REPORT.json"
    ).read_text()
)

assert init["simulation_only"] is True
assert init["hardware_deployment_allowed"] is False
assert init["strict_collision_free"] is True

assert contract["status"] == "PASS"
assert contract["hold_command_accepted"] is True

names = contract["joint_names"]

initial_state = np.asarray(
    contract["initial_state"],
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

max_step = np.asarray(
    contract["max_step"],
    dtype=float,
)

assert len(names) == 6

for array in (
    initial_state,
    lower,
    upper,
    max_step,
):
    assert array.shape == (6,)
    assert np.isfinite(array).all()

assert np.all(max_step > 0)

# ============================================================
# 2. Load B399 safety adapter
# ============================================================

adapter_path = (
    ROOT
    / "outputs/b399_safety/b399_4/unified_action.py"
)

assert adapter_path.is_file()

spec = importlib.util.spec_from_file_location(
    "b407_10_2_b399_adapter",
    adapter_path,
)

assert spec is not None
assert spec.loader is not None

safety = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = safety
spec.loader.exec_module(safety)

envelope = safety.SafetyEnvelope(
    lower=tuple(lower),
    upper=tuple(upper),
    max_step=tuple(max_step),
    mode="OFFLINE_TEST_ONLY",
)

schema = safety.ActionSchema(
    names=safety.JOINT_NAMES,
    units=safety.JOINT_UNITS,
    semantic="absolute_position",
)

adapter = safety.UnifiedActionAdapter(envelope)

adapter.initialize(
    "SMOLVLA",
    initial_state.copy(),
    schema,
)

# ============================================================
# 3. Initialize MuJoCo
# ============================================================

model = mujoco.MjModel.from_xml_path(
    init["scene"]
)

data = mujoco.MjData(model)

assert model.nu == 6

qids = []

for name in names:

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    assert jid >= 0, name

    qids.append(
        int(model.jnt_qposadr[jid])
    )

qids = np.asarray(qids, dtype=int)

initial_joint_rad = np.asarray(
    init["initial_joint_rad"],
    dtype=float,
)

assert initial_joint_rad.shape == (6,)

data.qpos[qids] = initial_joint_rad

object_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert object_jid >= 0

object_qadr = int(
    model.jnt_qposadr[object_jid]
)

data.qpos[
    object_qadr:object_qadr + 7
] = init["initial_object_qpos"]

mujoco.mj_forward(model, data)

# The previous B407.10.1 test used this exact hold target.
# It is not a newly predicted SmolVLA action.

hold_action = initial_state.copy()

# Verify the initial state agrees with the simulation qpos.
# First five joints are represented in degrees in the B399 schema.

# The initial-state comparison is performed after the
# simulation-only gripper mapping is defined below.



# ============================================================
# Simulation-only gripper mapping
# ============================================================

gripper_actuator_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper",
)

assert gripper_actuator_id >= 0, "GRIPPER_ACTUATOR_NOT_FOUND"

grip_lo, grip_hi = map(
    float,
    model.actuator_ctrlrange[gripper_actuator_id],
)

assert np.isfinite([grip_lo, grip_hi]).all()
assert grip_hi > grip_lo


def read_sim_state():
    state = np.zeros(6, dtype=float)

    state[:5] = np.rad2deg(
        data.qpos[qids[:5]]
    )

    # Simulation-only mapping; not a physical calibration.
    state[5] = (
        (data.qpos[qids[5]] - grip_lo)
        / (grip_hi - grip_lo)
        * 100.0
    )

    return state


def action_to_sim_ctrl(action):
    action = np.asarray(action, dtype=float)

    assert action.shape == (6,)
    assert np.isfinite(action).all()

    ctrl = np.zeros(6, dtype=float)

    ctrl[:5] = np.deg2rad(action[:5])

    ctrl[5] = (
        grip_lo
        + action[5] / 100.0
        * (grip_hi - grip_lo)
    )

    return ctrl


# ============================================================
# 4. Closed-loop execution
# ============================================================

sim_initial_deg = read_sim_state()

assert np.allclose(
    sim_initial_deg,
    initial_state,
    atol=1e-3,
), (
    "INITIAL_STATE_MAPPING_MISMATCH",
    sim_initial_deg,
    initial_state,
)

accepted = 0
rejected = 0

max_tracking_error = 0.0
max_contact_count = 0

finite_state = True
reject_reason = None

records = []

for step in range(200):

    # Read the actual current MuJoCo joint state.
    current_state = read_sim_state()

    assert np.isfinite(current_state).all()

    # Safe hold controller, not a model-generated action.
    candidate_action = hold_action.copy()

    try:

        safe_action = adapter.validate(
            "SMOLVLA",
            candidate_action,
            schema,
        )

    except safety.SafetyReject as exc:

        rejected += 1
        reject_reason = str(exc)

        print(
            "B399_REJECT:",
            step,
            reject_reason,
        )

        # Fail closed: no MuJoCo step after rejection.
        break

    safe_action = np.asarray(
        safe_action,
        dtype=float,
    ).reshape(-1)

    assert safe_action.shape == (6,)
    assert np.isfinite(safe_action).all()

    # Convert the validated absolute-position command
    # into the previously tested simulation control units.
    safe_ctrl = action_to_sim_ctrl(safe_action)

    data.ctrl[:] = safe_ctrl

    mujoco.mj_step(model, data)

    accepted += 1

    actual = data.qpos[qids].copy()
    feedback_state = read_sim_state()

    assert np.isfinite(feedback_state).all()

    error = float(
        np.max(
            np.abs(actual - safe_ctrl)
        )
    )

    max_tracking_error = max(
        max_tracking_error,
        error,
    )

    max_contact_count = max(
        max_contact_count,
        int(data.ncon),
    )

    finite = bool(
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and np.isfinite(data.ctrl).all()
    )

    if not finite:
        finite_state = False
        break

    records.append({
        "step": step,
        "time": float(data.time),
        "accepted": True,
        "tracking_error_rad": error,
        "contact_count": int(data.ncon),
    })

# ============================================================
# 5. Final verification
# ============================================================

success = bool(
    accepted == 200
    and rejected == 0
    and finite_state
    and not adapter.latched
    and max_tracking_error < 0.01
)

report = {
    "stage": "B407.10.2",
    "status": "PASS" if success else "FAIL",
    "simulation_steps": accepted,
    "simulation_time": float(data.time),
    "b399_accepted": accepted,
    "b399_rejected": rejected,
    "b399_latched": bool(adapter.latched),
    "reject_reason": reject_reason,
    "finite_state": finite_state,
    "max_tracking_error_rad": max_tracking_error,
    "max_contact_count": max_contact_count,
    "action_source_label": "SMOLVLA",
    "actual_action_origin": "VERIFIED_HOLD_COMMAND",
    "real_smolvla_prediction_executed": False,
    "physical_mapping_verified": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
    "records": records,
}

path = OUT / "B407_10_2_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print()
print("========== B407.10.2 FINAL ==========")
print("STATUS:", report["status"])
print("SIMULATION_STEPS:", accepted)
print("SIMULATION_TIME:", data.time)
print("B399_ACCEPTED:", accepted)
print("B399_REJECTED:", rejected)
print("B399_LATCHED:", adapter.latched)
print("FINITE_STATE:", finite_state)
print("MAX_TRACKING_ERROR_RAD:", max_tracking_error)
print("MAX_CONTACT_COUNT:", max_contact_count)
print("REAL_SMOLVLA_PREDICTION_EXECUTED: False")
print("PHYSICAL_MAPPING_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)

assert success, "B407_10_2_SAFETY_CLOSED_LOOP_FAILED"
