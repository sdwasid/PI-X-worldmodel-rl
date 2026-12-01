import os
import json
import re
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b399_safety/b399_2"

ACT_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

SMOL_ROOT = (
    ROOT
    / "outputs/b398_vla/b398_3_finetune"
    / "B398_3_6_SMOLVLA_1000"
    / "checkpoints/001000/pretrained_model"
)

SOURCE_ROOT = (
    Path.home()
    / "Downloads/lerobot061-src"
)

print("========== B399.2 SOURCE AUDIT ==========")

paths = {
    "dataset_info": ACT_ROOT / "meta/info.json",
    "smolvla_config": SMOL_ROOT / "config.json",
    "smolvla_preprocessor": SMOL_ROOT / "policy_preprocessor.json",
    "smolvla_postprocessor": SMOL_ROOT / "policy_postprocessor.json",
}

for name, path in paths.items():
    print(name, "EXISTS:", path.is_file(), path)

def load_json(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

dataset_info = load_json(paths["dataset_info"])
smol_config = load_json(paths["smolvla_config"])

print()
print("========== DATASET ACTION SCHEMA ==========")

if dataset_info is not None:
    features = dataset_info.get("features", {})

    for key in [
        "observation.state",
        "action",
    ]:
        print(
            key,
            json.dumps(
                features.get(key),
                ensure_ascii=False,
            ),
        )
else:
    print("DATASET_INFO_MISSING")

print()
print("========== SMOLVLA CONFIG ==========")

if smol_config is not None:

    for key, value in smol_config.items():

        if any(
            word in key.lower()
            for word in [
                "input",
                "output",
                "action",
                "state",
                "normal",
                "chunk",
                "step",
            ]
        ):
            print(
                key,
                json.dumps(
                    value,
                    ensure_ascii=False,
                )[:2000],
            )

else:
    print("SMOLVLA_CONFIG_MISSING")

print()
print("========== PROCESSOR FILES ==========")

for name in [
    "smolvla_preprocessor",
    "smolvla_postprocessor",
]:

    path = paths[name]

    if not path.is_file():
        print(name, "NOT_FOUND")
        continue

    data = load_json(path)

    print(
        name,
        json.dumps(
            data,
            ensure_ascii=False,
        )[:5000],
    )

print()
print("========== SOURCE KEYWORD SCAN ==========")

keywords = re.compile(
    r"action|motor|joint|degree|radian|normaliz|"
    r"Goal_Position|present_position",
    re.IGNORECASE,
)

candidate_files = [
    SOURCE_ROOT / "src/lerobot/robots/so_follower/so_follower.py",
    SOURCE_ROOT / "src/lerobot/robots/so101_follower/so101_follower.py",
    SOURCE_ROOT / "src/lerobot/rollout/residual_control.py",
]

for path in candidate_files:

    if not path.is_file():
        continue

    print()
    print("FILE:", path)

    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    matches = [
        (i, line)
        for i, line in enumerate(lines, 1)
        if keywords.search(line)
    ]

    for i, line in matches[:35]:
        print(f"{i}: {line[:180]}")

print()
print("========== B399.2 LATCH TEST ==========")


class SafetyReject(Exception):
    pass


class SafetyLatch:

    def __init__(self, lower, upper, max_step):

        self.lower = np.asarray(
            lower, dtype=np.float64
        )

        self.upper = np.asarray(
            upper, dtype=np.float64
        )

        self.max_step = np.asarray(
            max_step, dtype=np.float64
        )

        assert self.lower.shape == (6,)
        assert self.upper.shape == (6,)
        assert self.max_step.shape == (6,)

        assert np.isfinite(self.lower).all()
        assert np.isfinite(self.upper).all()
        assert np.isfinite(self.max_step).all()

        assert np.all(self.lower < self.upper)
        assert np.all(self.max_step > 0)

        self.latched = False
        self.reason = None
        self.previous = None

    def reset(self):

        self.latched = False
        self.reason = None
        self.previous = None

    def check(self, action):

        if self.latched:
            raise SafetyReject(
                "LATCHED:" + str(self.reason)
            )

        try:
            action = np.asarray(
                action,
                dtype=np.float64,
            )

            if action.shape != (6,):
                raise SafetyReject("INVALID_SHAPE")

            if not np.isfinite(action).all():
                raise SafetyReject("NONFINITE")

            if np.any(action < self.lower):
                raise SafetyReject("LOWER_LIMIT")

            if np.any(action > self.upper):
                raise SafetyReject("UPPER_LIMIT")

            if self.previous is not None:

                delta = np.abs(
                    action - self.previous
                )

                if np.any(delta > self.max_step):
                    raise SafetyReject("STEP_LIMIT")

            self.previous = action.copy()

            return action.copy()

        except SafetyReject as e:

            self.latched = True
            self.reason = str(e)

            raise


lower = np.full(6, -100.0)
upper = np.full(6, 100.0)
max_step = np.full(6, 5.0)

guard = SafetyLatch(
    lower,
    upper,
    max_step,
)

tests = {}


def expect_pass(name, fn):

    try:
        fn()
        tests[name] = "PASS"
        print(name, "PASS")

    except Exception as e:
        tests[name] = "FAIL"
        print(name, "FAIL", str(e))


def expect_reject(name, fn):

    try:
        fn()
        tests[name] = "FAIL"
        print(name, "FAIL_NOT_REJECTED")

    except SafetyReject as e:
        tests[name] = "PASS"
        print(name, "PASS", str(e))


expect_pass(
    "VALID_FIRST_ACTION",
    lambda: guard.check(np.zeros(6)),
)

expect_pass(
    "VALID_NEXT_ACTION",
    lambda: guard.check(np.ones(6)),
)

expect_reject(
    "STEP_LIMIT_LATCH",
    lambda: guard.check(np.full(6, 20.0)),
)

expect_reject(
    "LATCHED_REJECT",
    lambda: guard.check(np.ones(6)),
)

expect_pass(
    "EXPLICIT_RESET",
    guard.reset,
)

expect_pass(
    "VALID_AFTER_RESET",
    lambda: guard.check(np.zeros(6)),
)

guard.reset()

expect_reject(
    "NAN_LATCH",
    lambda: guard.check(
        np.array([0, 0, np.nan, 0, 0, 0])
    ),
)

expect_reject(
    "NAN_LATCH_PERSISTS",
    lambda: guard.check(np.zeros(6)),
)

print()
print("========== B399.2 FINAL ==========")

passed = all(
    value == "PASS"
    for value in tests.values()
)

report = {
    "stage": "B399.2",
    "tests": tests,
    "latch_tests_passed": passed,
    "dataset_info_found": dataset_info is not None,
    "smolvla_config_found": smol_config is not None,
    "action_semantics_verified": False,
    "hardware_limits_verified": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

path = OUT / "B399_2_AUDIT_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("LATCH_TESTS_PASS:", passed)
print("ACTION_SEMANTICS_VERIFIED: False")
print("REPORT:", path)
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")

assert passed, "B399_2_LATCH_TEST_FAILED"
