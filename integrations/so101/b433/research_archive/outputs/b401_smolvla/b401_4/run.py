import os
import sys
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b401_smolvla/b401_4"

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
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

with np.load(DATA, allow_pickle=False) as f:
    fine = np.asarray(
        f["finetuned"],
        dtype=np.float64,
    )

assert fine.shape == (20, 50, 6)
assert np.isfinite(fine).all()

# 1. Smooth5：因果滑动平均
smooth = np.empty_like(fine)

for t in range(50):
    smooth[:, t] = fine[
        :, max(0, t - 4):t + 1, :
    ].mean(axis=1)

# 2. Start3：只调整J1～J5
processed = smooth.copy()

for t in range(1, 3):
    alpha = t / 3.0

    processed[:, t, :5] = (
        (1.0 - alpha) * smooth[:, 0, :5]
        + alpha * smooth[:, t, :5]
    )

schema = ActionSchema(
    names=JOINT_NAMES,
    units=JOINT_UNITS,
)

# 以下仅为离线测试包络，不代表真机物理限位。
envelope = SafetyEnvelope(
    lower=(-100., -100., -100., -100., -100., 0.),
    upper=(100., 100., 100., 100., 100., 100.),
    max_step=(5., 5., 5., 5., 5., 5.),
    mode="OFFLINE_TEST_ONLY",
)

records = []

total_accepted = 0
total_rejected = 0
episodes_with_rejection = 0
episodes_init_rejected = 0

print("========== B401.4 OFFLINE REPLAY ==========")

for ep in range(processed.shape[0]):

    guard = UnifiedActionAdapter(envelope)

    # 首帧仅作为假设初始状态。
    # 这不是机器人实测状态。
    initial = processed[ep, 0].copy()

    record = {
        "episode": ep,
        "accepted": 0,
        "rejected": 0,
        "first_reject_step": None,
        "first_reject_reason": None,
        "initialization_accepted": False,
        "latch_persisted": None,
    }

    try:
        guard.initialize(
            "SMOLVLA",
            initial,
            schema,
        )

        record["initialization_accepted"] = True

    except SafetyReject as e:
        record["first_reject_step"] = 0
        record["first_reject_reason"] = str(e)
        episodes_init_rejected += 1

    if record["initialization_accepted"]:

        for step in range(1, 50):

            action = processed[ep, step]

            try:
                guard.validate(
                    "SMOLVLA",
                    action,
                    schema,
                )

                record["accepted"] += 1

                # 仅用于离线假设回放：
                # 假设每次被接受的目标均被精确执行。
                # 不是真实测量反馈。
                guard.update_measured_state(action)

            except SafetyReject as e:

                record["rejected"] += 1

                if record["first_reject_step"] is None:
                    record["first_reject_step"] = step
                    record["first_reject_reason"] = str(e)

    # 如果出现拒绝，验证锁存后不能继续接受动作。
    if record["first_reject_step"] is not None:

        try:
            guard.validate(
                "SMOLVLA",
                initial,
                schema,
            )
            record["latch_persisted"] = False

        except SafetyReject:
            record["latch_persisted"] = True

        episodes_with_rejection += 1

    total_accepted += record["accepted"]
    total_rejected += record["rejected"]

    records.append(record)

    print(
        f"EP={ep:02d}",
        f"INIT={record['initialization_accepted']}",
        f"ACCEPTED={record['accepted']}",
        f"REJECTED={record['rejected']}",
        f"FIRST_REJECT={record['first_reject_step']}",
        f"REASON={record['first_reject_reason']}",
        f"LATCH={record['latch_persisted']}",
    )

# 统计时区分初始化拒绝和动作拒绝。
latch_verified = all(
    r["latch_persisted"] is True
    for r in records
    if r["first_reject_step"] is not None
)

report = {
    "stage": "B401.4",
    "episodes": 20,
    "steps_per_episode": 50,
    "accepted_actions": total_accepted,
    "rejected_actions": total_rejected,
    "episodes_with_rejection": episodes_with_rejection,
    "episodes_initialization_rejected": episodes_init_rejected,
    "latch_verified": latch_verified,
    "records": records,
    "policy": "SMOLVLA",
    "processing": "Smooth5 + Start3",
    "initial_state_source": "first_predicted_action",
    "state_feedback": "assumed_perfect_tracking",
    "real_measured_state_used": False,
    "action_units_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B401_4_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B401.4 FINAL ==========")
print("TOTAL_EPISODES:", 20)
print("ACCEPTED_ACTIONS:", total_accepted)
print("REJECTED_ACTIONS:", total_rejected)
print("EPISODES_WITH_REJECTION:", episodes_with_rejection)
print("INITIALIZATION_REJECTED:", episodes_init_rejected)
print("LATCH_VERIFIED:", latch_verified)
print("REAL_MEASURED_STATE_USED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)

assert latch_verified, "SAFETY_LATCH_VERIFICATION_FAILED"
