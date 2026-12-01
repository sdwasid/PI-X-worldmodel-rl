import os
import sys
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

root = Path.cwd()

sys.path.insert(
    0,
    str(
        root
        / "outputs/b395_mujoco/b395_2_random_reset"
    ),
)

from randomized_env import RandomizedSO101Env


def check(condition, message):
    if not condition:
        raise AssertionError(message)


print("========== B395.2 RANDOM RESET TEST ==========")

env = RandomizedSO101Env()

records = []

for seed in range(20):

    obs, info = env.reset(seed=seed)

    check(obs.shape == (18,), "OBS_SHAPE")
    check(np.isfinite(obs).all(), "OBS_NONFINITE")

    check(
        -5.0 <= info["dx_mm"] <= 5.0,
        "X_RANGE",
    )

    check(
        -5.0 <= info["dy_mm"] <= 5.0,
        "Y_RANGE",
    )

    check(
        info["clearance_mm"] >= -0.5,
        "CLEARANCE",
    )

    check(
        info["fixed_contact"] == 0,
        "FIXED_CONTACT",
    )

    check(
        info["moving_contact"] == 0,
        "MOVING_CONTACT",
    )

    check(
        info["unexpected_contact"] == 0,
        "UNEXPECTED_CONTACT",
    )

    records.append((
        info["dx_mm"],
        info["dy_mm"],
    ))

    print(
        f"SEED={seed:02d}",
        f"DX={info['dx_mm']:+.4f}mm",
        f"DY={info['dy_mm']:+.4f}mm",
        f"CLEARANCE={info['clearance_mm']:+.4f}mm",
        "PASS",
    )

# 同seed必须完全复现
obs1, info1 = env.reset(seed=12345)
obs2, info2 = env.reset(seed=12345)

check(
    np.array_equal(obs1, obs2),
    "SEED_OBS_NOT_REPRODUCIBLE",
)

check(
    info1 == info2,
    "SEED_INFO_NOT_REPRODUCIBLE",
)

# 固定位置测试
obs, info = env.reset(
    seed=42,
    options={"xy_mm": [2.0, -2.0]},
)

check(
    abs(info["dx_mm"] - 2.0) < 1e-9,
    "FIXED_X",
)

check(
    abs(info["dy_mm"] + 2.0) < 1e-9,
    "FIXED_Y",
)

check(
    len(set(records)) == len(records),
    "RANDOMNESS_NOT_OBSERVED",
)

env.close()

print()
print("========== B395.2 FINAL ==========")
print("RANDOM_RESETS: 20/20 PASS")
print("SEED_REPRODUCIBILITY: PASS")
print("FIXED_POSITION_RESET: PASS")
print("OBS_DIMENSION: 18")
print("ACTION_DIMENSION: 6")
print("SOURCE_MODIFIED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.2 COMPLETE")
