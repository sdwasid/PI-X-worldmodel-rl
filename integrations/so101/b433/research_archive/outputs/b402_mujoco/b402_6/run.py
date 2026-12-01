import os
import sys
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b399_safety/b399_4"),
)

from unified_action import (
    UnifiedActionAdapter,
    ActionSchema,
    SafetyEnvelope,
    SafetyReject,
    JOINT_NAMES,
    JOINT_UNITS,
)

DATA = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

OUT = ROOT / "outputs/b402_mujoco/b402_6"

with np.load(DATA, allow_pickle=False) as f:
    states = np.asarray(
        f["states"],
        dtype=np.float64,
    )

    fine = np.asarray(
        f["finetuned"],
        dtype=np.float64,
    )

assert states.shape == (20, 6)
assert fine.shape == (20, 50, 6)
assert np.isfinite(states).all()
assert np.isfinite(fine).all()

schema = ActionSchema(
    names=JOINT_NAMES,
    units=JOINT_UNITS,
)

# 仅用于离线预检，不是真机安全限位。
envelope = SafetyEnvelope(
    lower=(-100.,) * 5 + (0.,),
    upper=(100.,) * 6,
    max_step=(5.,) * 6,
    mode="OFFLINE_TEST_ONLY",
)

records = []

accepted = 0
rejected = 0
initialization_rejected = 0
latch_pass = True

print("========== B402.6 REAL STATE SAFETY PRECHECK ==========")

for ep in range(20):

    guard = UnifiedActionAdapter(envelope)

    state = states[ep]
    action = fine[ep, 0]

    record = {
        "sample": ep,
        "initialization_accepted": False,
        "action_accepted": False,
        "reject_reason": None,
        "latch_verified": None,
        "max_abs_delta": float(
            np.max(np.abs(action - state))
        ),
    }

    try:
        guard.initialize(
            "SMOLVLA",
            state,
            schema,
        )

        record["initialization_accepted"] = True

    except SafetyReject as e:
        initialization_rejected += 1
        record["reject_reason"] = str(e)

    if record["initialization_accepted"]:

        try:
            guard.validate(
                "SMOLVLA",
                action,
                schema,
            )

            record["action_accepted"] = True
            accepted += 1

        except SafetyReject as e:
            rejected += 1
            record["reject_reason"] = str(e)

    if record["reject_reason"] is not None:

        try:
            guard.validate(
                "SMOLVLA",
                action,
                schema,
            )

            record["latch_verified"] = False
            latch_pass = False

        except SafetyReject as e:
            record["latch_verified"] = str(e).startswith(
                "LATCHED:"
            )

            if not record["latch_verified"]:
                latch_pass = False

    records.append(record)

    print(
        f"SAMPLE={ep:02d}",
        f"INIT={record['initialization_accepted']}",
        f"ACCEPT={record['action_accepted']}",
        f"MAX_DELTA={record['max_abs_delta']:.4f}",
        f"REASON={record['reject_reason']}",
        f"LATCH={record['latch_verified']}",
    )

report = {
    "stage": "B402.6",
    "samples": 20,
    "accepted_first_actions": accepted,
    "rejected_first_actions": rejected,
    "initialization_rejected": initialization_rejected,
    "latch_verified": latch_pass,
    "initial_state_source": "recorded_observation_state",
    "action_source": "finetuned_smolvla_first_action",
    "action_units_verified": False,
    "coordinate_alignment_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
    "records": records,
}

path = OUT / "B402_6_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B402.6 FINAL ==========")
print("ACCEPTED_FIRST_ACTIONS:", accepted)
print("REJECTED_FIRST_ACTIONS:", rejected)
print("INITIALIZATION_REJECTED:", initialization_rejected)
print("LATCH_VERIFIED:", latch_pass)
print("REAL_RECORDED_STATES_USED: True")
print("ACTION_UNITS_VERIFIED: False")
print("COORDINATE_ALIGNMENT_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)

assert latch_pass, "SAFETY_LATCH_FAILED"
assert accepted + rejected + initialization_rejected == 20
