import os
import json
from pathlib import Path

import numpy as np


assert os.environ.get("ACTIVE_SCALE") == "0.0", (
    "ACTIVE_SCALE_MUST_BE_ZERO"
)

ROOT = Path.cwd()

OUT = ROOT / "outputs/b399_safety/b399_1"

DATA = (
    ROOT
    / "outputs/b398_vla/b398_4_evaluation"
    / "B398_3_14_ACTIONS.npz"
)

assert DATA.is_file(), "B398_ACTION_DATA_MISSING"

with np.load(DATA) as z:
    base = z["base"]
    fine = z["finetuned"]
    reference = z["reference"]

assert base.shape == fine.shape == reference.shape == (
    20, 50, 6
)

for x in [base, fine, reference]:
    assert np.isfinite(x).all()


class SafetyReject(Exception):
    pass


class ActionAdapter:

    @staticmethod
    def adapt(action, source):

        if source not in ("ACT", "SMOLVLA"):
            raise SafetyReject("UNKNOWN_POLICY")

        if isinstance(action, np.ndarray):
            if action.dtype.kind not in "fi":
                raise SafetyReject("INVALID_ACTION_DTYPE")

        try:
            arr = np.asarray(action, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise SafetyReject("INVALID_ACTION_TYPE")

        if arr.shape != (6,):
            raise SafetyReject("INVALID_ACTION_SHAPE")

        if not np.isfinite(arr).all():
            raise SafetyReject("NONFINITE_ACTION")

        return arr.copy()


class OfflineSafetyFilter:

    def __init__(self, lower, upper, max_step):

        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.max_step = np.asarray(max_step, dtype=np.float64)

        assert self.lower.shape == (6,)
        assert self.upper.shape == (6,)
        assert self.max_step.shape == (6,)

        assert np.isfinite(self.lower).all()
        assert np.isfinite(self.upper).all()
        assert np.isfinite(self.max_step).all()

        assert np.all(self.lower < self.upper)
        assert np.all(self.max_step > 0)

    def check(self, action, previous=None):

        if action.shape != (6,):
            raise SafetyReject("INVALID_ACTION_SHAPE")

        if not np.isfinite(action).all():
            raise SafetyReject("NONFINITE_ACTION")

        if np.any(action < self.lower):
            raise SafetyReject("JOINT_LOWER_LIMIT")

        if np.any(action > self.upper):
            raise SafetyReject("JOINT_UPPER_LIMIT")

        if previous is not None:

            previous = np.asarray(
                previous,
                dtype=np.float64,
            )

            if previous.shape != (6,):
                raise SafetyReject("INVALID_PREVIOUS_SHAPE")

            if not np.isfinite(previous).all():
                raise SafetyReject("NONFINITE_PREVIOUS")

            if np.any(previous < self.lower) or np.any(previous > self.upper):
                raise SafetyReject("PREVIOUS_OUT_OF_BOUNDS")

            delta = np.abs(action - previous)

            if np.any(delta > self.max_step):
                raise SafetyReject("STEP_LIMIT")

        return action.copy()


def smooth5(x):

    result = np.empty_like(x)

    for t in range(x.shape[1]):

        start = max(0, t - 4)

        result[:, t] = x[:, start:t + 1].mean(
            axis=1
        )

    return result


# 仅用于离线模拟的边界。
# 不代表真实SO-ARM101物理限位。
lower = reference.min(axis=(0, 1)) - 5.0
upper = reference.max(axis=(0, 1)) + 5.0

# 仅用于离线模拟的单步变化阈值。
# 不代表真实机器人速度限制。
ref_delta = np.abs(np.diff(reference, axis=1))

max_step = np.maximum(
    np.percentile(ref_delta, 99, axis=(0, 1)) * 2.0,
    0.5,
)

safety = OfflineSafetyFilter(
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


print("========== B399.1 ADAPTER ==========")

valid = reference[0, 0].astype(np.float64)

expect_pass(
    "ACT_ADAPTER",
    lambda: ActionAdapter.adapt(valid, "ACT"),
)

expect_pass(
    "SMOLVLA_ADAPTER",
    lambda: ActionAdapter.adapt(valid, "SMOLVLA"),
)

expect_reject(
    "INVALID_DIMENSION",
    lambda: ActionAdapter.adapt(
        np.zeros(7), "ACT"
    ),
)

expect_reject(
    "UNKNOWN_POLICY",
    lambda: ActionAdapter.adapt(
        valid, "UNKNOWN"
    ),
)

expect_reject(
    "NAN_REJECTION",
    lambda: ActionAdapter.adapt(
        np.array([0, 0, np.nan, 0, 0, 0]),
        "SMOLVLA",
    ),
)

expect_reject(
    "INF_REJECTION",
    lambda: ActionAdapter.adapt(
        np.array([0, 0, np.inf, 0, 0, 0]),
        "ACT",
    ),
)

expect_reject(
    "STRING_REJECTION",
    lambda: ActionAdapter.adapt(
        np.array(["x"] * 6),
        "ACT",
    ),
)


print()
print("========== B399.1 SAFETY FILTER ==========")

center = (lower + upper) / 2.0

expect_pass(
    "VALID_ACTION",
    lambda: safety.check(center),
)

expect_pass(
    "VALID_ZERO_DELTA",
    lambda: safety.check(center, center),
)

expect_reject(
    "LOWER_LIMIT",
    lambda: safety.check(
        lower - 1.0
    ),
)

expect_reject(
    "UPPER_LIMIT",
    lambda: safety.check(
        upper + 1.0
    ),
)

expect_reject(
    "STEP_LIMIT",
    lambda: safety.check(
        center + max_step * 2.0,
        center,
    ),
)

expect_reject(
    "INVALID_PREVIOUS",
    lambda: safety.check(
        center,
        np.zeros(5),
    ),
)


print()
print("========== B399.1 RECORDED ACTION CHECK ==========")

smoothed = smooth5(fine)

def scan(name, actions):

    accepted = 0
    rejected = {}

    for episode in actions:

        previous = None

        for action in episode:

            try:
                normalized = ActionAdapter.adapt(
                    action,
                    "SMOLVLA",
                )

                safety.check(
                    normalized,
                    previous,
                )

                accepted += 1
                previous = normalized

            except SafetyReject as e:

                reason = str(e)

                rejected[reason] = (
                    rejected.get(reason, 0) + 1
                )

                # 拒绝后不更新previous，防止异常动作
                # 被错误地当成已经执行的动作。
                # 本测试继续扫描以统计问题数量。

    return {
        "accepted": accepted,
        "rejected": rejected,
        "total": int(actions.shape[0] * actions.shape[1]),
    }


raw_result = scan(
    "FINETUNED_RAW",
    fine,
)

smooth_result = scan(
    "FINETUNED_SMOOTH5",
    smoothed,
)

print("RAW:", raw_result)
print("SMOOTH5:", smooth_result)


print()
print("========== B399.1 FINAL ==========")

passed = all(
    value == "PASS"
    for value in tests.values()
)

report = {
    "stage": "B399.1",
    "tests": tests,
    "unit_tests_passed": passed,
    "offline_limits_only": True,
    "action_units_verified": False,
    "hardware_limits_verified": False,
    "raw_scan": raw_result,
    "smooth5_scan": smooth_result,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

path = OUT / "B399_1_OFFLINE_SAFETY_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("UNIT_TESTS_PASS:", passed)
print("RAW_REJECTED:", raw_result["rejected"])
print("SMOOTH5_REJECTED:", smooth_result["rejected"])
print("REPORT:", path)
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")

assert passed, "B399_1_UNIT_TEST_FAILURE"
