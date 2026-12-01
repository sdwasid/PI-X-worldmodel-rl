import json
import os
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b396_mujoco/b396_20_action_diagnosis/"
    "B396_20_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_21_direction_analysis/"
    "B396_21_RESULTS.json"
)

data = json.loads(SOURCE.read_text(encoding="utf-8"))

results = data["results"]

assert len(results) == 4

groups = {}

for item in results:
    key = (item["model"], float(item["x_mm"]))
    assert key not in groups
    groups[key] = item


def cosine(a, b):
    numerator = np.sum(a * b, axis=1)

    denominator = (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 1e-12,
    )


def array(item, field):
    rows = [
        r for r in item["records"]
        if r["hold"]
    ]

    assert len(rows) == 200

    values = np.asarray(
        [r[field] for r in rows],
        dtype=np.float64,
    )

    assert values.shape == (200, 6)
    assert np.isfinite(values).all()

    return values


def mean_l2(values):
    return float(
        np.linalg.norm(values, axis=1).mean()
    )


output = []

print("========== B396.21 DIRECTION ANALYSIS ==========")

for x in [13.25, 14.25]:

    b394 = groups[("B394", x)]
    b396 = groups[("B396", x)]

    steps394 = [
        r["step"]
        for r in b394["records"]
        if r["hold"]
    ]

    steps396 = [
        r["step"]
        for r in b396["records"]
        if r["hold"]
    ]

    assert steps394 == steps396

    raw394 = array(b394, "raw_action")
    raw396 = array(b396, "raw_action")

    applied394 = array(b394, "applied_action")
    applied396 = array(b396, "applied_action")

    # 反事实动作比较：
    # 将两个策略的原始输出都缩放到0.60。
    # 这里只计算向量，不执行仿真。
    common_scale394 = raw394 * 0.60
    common_scale396 = raw396 * 0.60

    raw_cos = cosine(raw394, raw396)

    assert np.isfinite(raw_cos).all()

    raw_delta = raw396 - raw394

    actual_delta = applied396 - applied394

    common_delta = (
        common_scale396 - common_scale394
    )

    # 仅作代数分解：
    # 实际差异 = 策略差异项 + 缩放差异项
    policy_component = (
        0.60 * (raw396 - raw394)
    )

    scale_component = (
        (0.60 - 1.00) * raw394
    )

    assert np.allclose(
        actual_delta,
        policy_component + scale_component,
        atol=1e-6,
    )

    mean_raw394 = raw394.mean(axis=0)
    mean_raw396 = raw396.mean(axis=0)

    mean_applied394 = applied394.mean(axis=0)
    mean_applied396 = applied396.mean(axis=0)

    opposite_dimensions = [
        i
        for i in range(6)
        if (
            abs(mean_raw394[i]) > 1e-6
            and abs(mean_raw396[i]) > 1e-6
            and np.sign(mean_raw394[i])
            != np.sign(mean_raw396[i])
        )
    ]

    record = {
        "x_mm": x,
        "mean_raw_b394": mean_raw394.tolist(),
        "mean_raw_b396": mean_raw396.tolist(),
        "mean_applied_b394": mean_applied394.tolist(),
        "mean_applied_b396": mean_applied396.tolist(),
        "raw_cosine_mean": float(
            raw_cos.mean()
        ),
        "raw_cosine_min": float(
            raw_cos.min()
        ),
        "raw_action_difference_mean_l2": mean_l2(
            raw_delta
        ),
        "actual_applied_difference_mean_l2": mean_l2(
            actual_delta
        ),
        "common_scale_difference_mean_l2": mean_l2(
            common_delta
        ),
        "policy_component_mean_l2": mean_l2(
            policy_component
        ),
        "scale_component_mean_l2": mean_l2(
            scale_component
        ),
        "opposite_mean_sign_dimensions": (
            opposite_dimensions
        ),
    }

    output.append(record)

    print()
    print(f"POSITION_X_MM: +{x:.2f}")

    print(
        "B394_RAW_MEAN:",
        np.round(mean_raw394, 6).tolist(),
    )

    print(
        "B396_RAW_MEAN:",
        np.round(mean_raw396, 6).tolist(),
    )

    print(
        "B394_APPLIED_MEAN:",
        np.round(mean_applied394, 6).tolist(),
    )

    print(
        "B396_APPLIED_MEAN:",
        np.round(mean_applied396, 6).tolist(),
    )

    print(
        "RAW_COSINE_MEAN:",
        round(record["raw_cosine_mean"], 6),
    )

    print(
        "RAW_COSINE_MIN:",
        round(record["raw_cosine_min"], 6),
    )

    print(
        "RAW_ACTION_DIFFERENCE_MEAN_L2:",
        round(
            record["raw_action_difference_mean_l2"],
            6,
        ),
    )

    print(
        "ACTUAL_APPLIED_DIFFERENCE_MEAN_L2:",
        round(
            record["actual_applied_difference_mean_l2"],
            6,
        ),
    )

    print(
        "COMMON_SCALE_DIFFERENCE_MEAN_L2:",
        round(
            record["common_scale_difference_mean_l2"],
            6,
        ),
    )

    print(
        "POLICY_COMPONENT_MEAN_L2:",
        round(
            record["policy_component_mean_l2"],
            6,
        ),
    )

    print(
        "SCALE_COMPONENT_MEAN_L2:",
        round(
            record["scale_component_mean_l2"],
            6,
        ),
    )

    print(
        "OPPOSITE_MEAN_SIGN_DIMENSIONS:",
        opposite_dimensions,
    )

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.21",
            "results": output,
            "note": (
                "Counterfactual action comparison only. "
                "No environment rollout was performed. "
                "Different policies follow different "
                "observation trajectories."
            ),
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.21 SUMMARY ==========")
print("POSITIONS:", len(output))
print("ACTION_DIMENSIONS:", 6)
print("HOLD_FRAMES_PER_POLICY:", 200)
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", OUT)
print("B396.21 DIRECTION ANALYSIS COMPLETE")
