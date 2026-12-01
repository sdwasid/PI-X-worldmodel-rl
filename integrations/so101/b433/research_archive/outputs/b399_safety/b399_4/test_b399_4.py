import os
import json
import sys
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from unified_action import (
    JOINT_NAMES,
    JOINT_UNITS,
    ActionSchema,
    SafetyEnvelope,
    UnifiedActionAdapter,
    SafetyReject,
)


SCHEMA = ActionSchema(
    names=JOINT_NAMES,
    units=JOINT_UNITS,
)

# Synthetic offline-only bounds.
# Not derived from the real robot's physical limits.
ENVELOPE = SafetyEnvelope(
    lower=(-100.0,) * 5 + (0.0,),
    upper=(100.0,) * 6,
    max_step=(5.0,) * 6,
)

tests = {}


def guard():
    return UnifiedActionAdapter(ENVELOPE)


def expect_pass(name, fn):
    try:
        fn()
        tests[name] = "PASS"
        print(name, "PASS")
    except Exception as e:
        tests[name] = "FAIL"
        print(name, "FAIL", repr(e))


def expect_reject(name, fn, expected=None):
    try:
        fn()
        tests[name] = "FAIL"
        print(name, "FAIL_NOT_REJECTED")
    except SafetyReject as e:
        if expected and expected not in str(e):
            tests[name] = "FAIL"
            print(name, "WRONG_REJECTION", str(e))
        else:
            tests[name] = "PASS"
            print(name, "PASS", str(e))


def initial_state():
    return np.array(
        [0., 0., 0., 0., 0., 50.]
    )


print("========== B399.4 UNIT TESTS ==========")

g = guard()

expect_reject(
    "NO_STATE_REJECT",
    lambda: g.validate(
        "ACT",
        initial_state(),
        SCHEMA,
    ),
    "STATE_NOT_INITIALIZED",
)

expect_reject(
    "NO_STATE_LATCH_PERSISTS",
    lambda: g.initialize(
        "ACT",
        initial_state(),
        SCHEMA,
    ),
    "LATCHED",
)

expect_pass("EXPLICIT_RESET", g.reset)

expect_pass(
    "ACT_INITIALIZE",
    lambda: g.initialize(
        "ACT",
        initial_state(),
        SCHEMA,
    ),
)

expect_pass(
    "ACT_VALID_ACTION",
    lambda: g.validate(
        "ACT",
        initial_state() + 1.0,
        SCHEMA,
    ),
)

expect_pass(
    "MEASURED_STATE_UPDATE",
    lambda: g.update_measured_state(
        initial_state() + 1.0
    ),
)

expect_reject(
    "STEP_LIMIT_LATCH",
    lambda: g.validate(
        "ACT",
        initial_state() + 20.0,
        SCHEMA,
    ),
    "STEP_LIMIT",
)

expect_reject(
    "LATCH_PERSISTS",
    lambda: g.validate(
        "ACT",
        initial_state(),
        SCHEMA,
    ),
    "LATCHED",
)

g.reset()

expect_pass(
    "SMOLVLA_INITIALIZE",
    lambda: g.initialize(
        "SMOLVLA",
        initial_state(),
        SCHEMA,
    ),
)

expect_pass(
    "SMOLVLA_VALID_ACTION",
    lambda: g.validate(
        "SMOLVLA",
        initial_state(),
        SCHEMA,
    ),
)

expect_reject(
    "POLICY_SWITCH_REJECT",
    lambda: g.validate(
        "ACT",
        initial_state(),
        SCHEMA,
    ),
    "POLICY_SWITCH_REQUIRES_RESET",
)

g.reset()

expect_pass(
    "RESET_REQUIRES_REINITIALIZATION",
    lambda: (
        None
        if g.current_state is None
        else (_ for _ in ()).throw(
            AssertionError("STALE_STATE")
        )
    ),
)

expect_reject(
    "NAN_STATE_REJECT",
    lambda: g.initialize(
        "ACT",
        [0, 0, float("nan"), 0, 0, 50],
        SCHEMA,
    ),
    "NONFINITE",
)

g.reset()

bad_schema = ActionSchema(
    names=tuple(reversed(JOINT_NAMES)),
    units=JOINT_UNITS,
)

expect_reject(
    "JOINT_ORDER_REJECT",
    lambda: g.initialize(
        "ACT",
        initial_state(),
        bad_schema,
    ),
    "JOINT_ORDER_MISMATCH",
)

g.reset()

bad_units = ActionSchema(
    names=JOINT_NAMES,
    units=("radian",) * 5 + ("normalized_0_100",),
)

expect_reject(
    "UNIT_MISMATCH_REJECT",
    lambda: g.initialize(
        "ACT",
        initial_state(),
        bad_units,
    ),
    "UNIT_MISMATCH",
)

g.reset()

expect_pass(
    "REINITIALIZE_AFTER_RESET",
    lambda: g.initialize(
        "ACT",
        initial_state(),
        SCHEMA,
    ),
)

expect_reject(
    "INF_ACTION_REJECT",
    lambda: g.validate(
        "ACT",
        [0, 0, float("inf"), 0, 0, 50],
        SCHEMA,
    ),
    "NONFINITE",
)

print()
print("========== B399.4 REAL DATA SCHEMA ==========")

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "meta/info.json"
)

if DATA.is_file():

    info = json.loads(
        DATA.read_text(encoding="utf-8")
    )

    features = info["features"]

    action_names = tuple(
        features["action"]["names"]
    )

    state_names = tuple(
        features["observation.state"]["names"]
    )

    schema_match = (
        action_names == JOINT_NAMES
        and state_names == JOINT_NAMES
    )

else:
    schema_match = False

print("DATASET_SCHEMA_MATCH:", schema_match)

tests["DATASET_SCHEMA_MATCH"] = (
    "PASS" if schema_match else "FAIL"
)

print()
print("========== B399.4 FINAL ==========")

passed = all(
    value == "PASS"
    for value in tests.values()
)

report = {
    "stage": "B399.4",
    "tests": tests,
    "offline_tests_passed": passed,
    "dataset_schema_match": schema_match,
    "joint_units_assumed_from_default_config": True,
    "actual_collection_units_verified": False,
    "hardware_limits_verified": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
    "next_stage": "B400_MUJOCO_OFFLINE_CLOSED_LOOP",
}

path = HERE / "B399_4_FINAL_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("OFFLINE_TESTS_PASS:", passed)
print("DATASET_SCHEMA_MATCH:", schema_match)
print("ACTION_UNITS_VERIFIED: False")
print("HARDWARE_LIMITS_VERIFIED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)

assert passed, "B399_4_OFFLINE_TEST_FAILED"
