import os
import sys
import json
import inspect
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

from randomized_env import RandomizedSO101Env

positions = [
    ("X_PLUS_10", 10.0, 0.0),
    ("X_MINUS_10", -10.0, 0.0),
    ("Y_PLUS_10", 0.0, 10.0),
    ("Y_MINUS_10", 0.0, -10.0),
    ("X_PLUS_15", 15.0, 0.0),
    ("X_MINUS_15", -15.0, 0.0),
    ("Y_PLUS_15", 0.0, 15.0),
    ("Y_MINUS_15", 0.0, -15.0),
]

print("========== CONTACT FUNCTION SOURCE ==========")

print(inspect.getsource(
    RandomizedSO101Env._contact_state
))

print()
print("========== RESET FUNCTION SOURCE ==========")

print(inspect.getsource(
    RandomizedSO101Env.reset
))

results = []

print()
print("========== B395.6.1.2 RAW CONTACT AUDIT ==========")

for name, dx, dy in positions:

    env = RandomizedSO101Env()

    try:
        obs, info = env.reset(
            seed=30000,
            options={"xy_mm": [dx, dy]},
        )

        contact = env._contact_state()
        clearance = float(env._clearance_mm())

        row = {
            "name": name,
            "dx_mm": dx,
            "dy_mm": dy,
            "reset_ok": True,
            "clearance_mm": clearance,
            "contact_type": type(contact).__name__,
            "contact_raw": [
                int(x) if isinstance(x, (int, bool))
                else float(x)
                for x in contact
            ],
            "reset_info": {
                k: (
                    v.item()
                    if hasattr(v, "item")
                    else v
                )
                for k, v in info.items()
                if isinstance(v, (int, float, bool, str))
                or hasattr(v, "item")
            },
        }

    except Exception as exc:

        row = {
            "name": name,
            "dx_mm": dx,
            "dy_mm": dy,
            "reset_ok": False,
            "error": repr(exc),
        }

    finally:
        env.close()

    results.append(row)

    print()
    print("POSITION:", name)
    print("RESET_OK:", row["reset_ok"])

    if row["reset_ok"]:
        print("CLEARANCE_MM:", row["clearance_mm"])
        print("CONTACT_TYPE:", row["contact_type"])
        print("CONTACT_RAW:", row["contact_raw"])
        print("RESET_INFO:", row["reset_info"])
    else:
        print("ERROR:", row["error"])

output = (
    ROOT
    / "outputs/b395_mujoco/b395_6_boundary"
    / "B395_6_1_2_RESULTS.json"
)

output.write_text(
    json.dumps(
        {
            "stage": "B395.6.1.2",
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B395.6.1.2 SUMMARY ==========")

print(
    "RESET_ACCEPTED:",
    sum(r["reset_ok"] for r in results),
)

print(
    "RESET_REJECTED:",
    sum(not r["reset_ok"] for r in results),
)

print("RESULT_FILE:", output)
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.6.1.2 COMPLETE")
