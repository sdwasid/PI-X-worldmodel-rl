import contextlib
import json
import os
import runpy
from pathlib import Path

import mujoco

from collision_observer import (
    CollisionObserver,
    run_tests,
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco").resolve()
SOURCE = ROOT / "b386_9_84/v15_replay.py"
OUT = ROOT / "b386_9_95"

assert SOURCE.is_file(), SOURCE

run_tests()

# 复制回放脚本，避免覆盖B386.9.84原有数据。
script = OUT / "v15_observed_replay.py"

content = SOURCE.read_text(encoding="utf-8")

old = 'OUT = ROOT / "b386_9_84"'
new = 'OUT = ROOT / "b386_9_95"'

assert content.count(old) == 1
assert "mujoco.mj_step(m, d)" in content

content = content.replace(old, new, 1)

if script.exists():
    assert script.read_text(encoding="utf-8") == content
else:
    script.write_text(content, encoding="utf-8")

observer = CollisionObserver()

original_step = mujoco.mj_step


def observed_step(model, data, *args, **kwargs):
    original_step(model, data, *args, **kwargs)
    observer.observe(model, data)


print("\n========== B386.9.95 LIVE COLLISION OBSERVER ==========")

log_path = OUT / "replay.log"

try:
    mujoco.mj_step = observed_step

    with log_path.open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log):
            runpy.run_path(
                str(script),
                run_name="__main__",
            )
finally:
    mujoco.mj_step = original_step

assert observer.steps > 1000, (
    f"UNEXPECTED_PHYSICS_STEPS: {observer.steps}"
)

summary, csv_path, report_path = observer.save(OUT)

print("PHYSICS_STEPS:", observer.steps)

print("\n========== CATEGORY SUMMARY ==========")

for category in (
    "SUPPORT",
    "OBJECT_WALL",
    "ROBOT_BIN",
):
    print(
        category,
        "CONTACT_STEPS:",
        summary["category_contact_steps"].get(
            category, 0
        ),
        "CONTACT_SAMPLES:",
        summary["category_contact_samples"].get(
            category, 0
        ),
    )

print("\n========== CONTACT PAIRS ==========")

for item in summary["contact_pairs"][:20]:
    print(
        item["pair"],
        "| SAMPLES:", item["samples"],
        "| MAX_PENETRATION_MM:",
        round(item["max_penetration_mm"], 4),
    )

print("\n========== FINAL VERDICT ==========")
print("COLLISION_OBSERVER_IMPLEMENTED: YES")
print("REAL_MUJOCO_CONTACTS_COLLECTED: YES")
print("SUPPORT_CONTACT_CLASSIFICATION: ENABLED")
print("OBJECT_WALL_CLASSIFICATION: ENABLED")
print("ROBOT_BIN_CLASSIFICATION: ENABLED")
print("COLLISION_PENALTY_CALIBRATED: NO")
print("PHYSICAL_SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("ORIGINAL_REPLAY_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("CSV:", csv_path)
print("REPORT:", report_path)
print("B386_9_95_COMPLETE")
