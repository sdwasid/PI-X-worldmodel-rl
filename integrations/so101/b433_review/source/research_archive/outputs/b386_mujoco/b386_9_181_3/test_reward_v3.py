import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "reward_v3", ROOT / "reward_v3.py"
)
import sys
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)

Reward = module.SO101RewardV3

initial = [0.10, 0.0, 0.05]
target = [0.30, 0.0, 0.05]
zero_action = [0.0] * 6

count = 0

def check(condition, label):
    global count
    assert condition, label
    count += 1
    print(f"PASS {count:02d}: {label}")

def step(reward, obj, tip=None, **kwargs):
    return reward.step(
        object_xyz=obj,
        gripper_xyz=tip if tip is not None else obj,
        dual_contact=kwargs.get("dual_contact", False),
        object_supported=kwargs.get("object_supported", False),
        object_speed_mps=kwargs.get("speed", 0.0),
        collision=kwargs.get("collision", False),
        residual_action=kwargs.get("action", zero_action),
        gripper_released=kwargs.get("released", False),
    )

r = Reward(initial, target)

# 1-3: No fake grasp, lift, or success.
x = step(r, initial, tip=[0.4, 0, 0.05])
check(x["components"]["grasp"] == 0, "no false grasp")
check(x["components"]["lift"] == 0, "no false lift")
check(not x["success"], "no false success")

# 4: Approach has positive progress.
x = step(r, initial, tip=[0.2, 0, 0.05])
check(x["components"]["approach"] > 0, "approach progress")

# 5-6: Grasp event only once.
x = step(r, initial, dual_contact=True)
check(x["components"]["grasp"] == 0.2, "grasp event")
x = step(r, initial, dual_contact=True)
check(x["components"]["grasp"] == 0, "no repeated grasp")

# 7-8: Lift only with current contact.
x = step(r, [0.1, 0, 0.08], dual_contact=False)
check(x["components"]["lift"] == 0, "lift requires contact")
x = step(r, [0.1, 0, 0.08], dual_contact=True)
check(x["components"]["lift"] == 0.5, "lift event")

# 9-10: Transport only rewards improved best progress.
x = step(r, [0.2, 0, 0.08], dual_contact=True)
check(x["components"]["transport"] > 0, "transport progress")
x = step(r, [0.2, 0, 0.08], dual_contact=True)
check(x["components"]["transport"] == 0, "no repeated progress")

# 11: Not successful simply by entering target.
x = step(r, target, dual_contact=True)
check(not x["success"], "target alone not success")

# 12: Stable placement must persist for configured frames.
r.reset()
step(r, initial, dual_contact=True)
step(r, [0.1, 0, 0.08], dual_contact=True)

for _ in range(4):
    x = step(
        r, target, object_supported=True, released=True
    )
check(not x["success"], "four stable frames insufficient")

# 13-14: Successful fifth stable frame.
x = step(
    r, target, object_supported=True, released=True
)
check(x["success"] and x["done"], "stable placement success")
check(
    x["components"]["success"] == 1.0,
    "single success bonus"
)

# 15: Episode cannot continue without reset.
try:
    step(r, target)
except RuntimeError:
    check(True, "reset required after success")
else:
    check(False, "reset required after success")

# 16: Unknown collision means incomplete reward.
r.reset()
x = step(r, initial, collision=None)
check(
    x["components"]["collision"] is None
    and not x["complete_reward_available"],
    "unknown collision is not zero penalty"
)

# 17: Known collision is penalized.
x = step(r, initial, collision=True)
check(x["components"]["collision"] == -1.0, "collision penalty")

# 18: Residual effort is penalized.
x = step(r, initial, action=[1.0] * 6)
check(x["components"]["action"] < 0, "action penalty")

# 19: NaN is rejected.
try:
    step(r, [float("nan"), 0, 0])
except ValueError:
    check(True, "reject NaN")
else:
    check(False, "reject NaN")

# 20: Invalid contact is rejected.
try:
    step(r, initial, dual_contact="yes")
except ValueError:
    check(True, "reject invalid contact")
else:
    check(False, "reject invalid contact")

# 21: Collision unknown cannot verify physical success.
r.reset()
step(r, initial, dual_contact=True)
step(r, [0.1, 0, 0.08], dual_contact=True)

for _ in range(5):
    x = step(
        r, target,
        object_supported=True,
        released=True,
        collision=None,
    )
check(not x["success"], "unknown collision blocks success")

# 22: Once collision becomes known clear, verify.
x = step(
    r, target,
    object_supported=True,
    released=True,
    collision=False,
)
check(x["success"], "clear collision enables confirmation")

result = {
    "stage": "B386.9.181.3",
    "unit_tests_passed": count,
    "expected_tests": 22,
    "synthetic_inputs_only": True,
    "physical_success_verified": False,
    "mujoco_closed_loop_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

assert count == 22
(ROOT / "reward_v3_unit_test_report.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)

print("\nREWARD_V3_UNIT_TESTS: 22/22 PASS")
print("SIMULATION_INTEGRATION: NOT_TESTED")
print("PHYSICAL_SUCCESS: NOT_VERIFIED")
print("PPO_TRAINING_READY: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_9_181_3_COMPLETE")
