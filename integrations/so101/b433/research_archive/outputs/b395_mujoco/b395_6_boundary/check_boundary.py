import os
import sys
import json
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

results = []

print("========== B395.6.1 BOUNDARY RESET ==========")

for name, dx, dy in positions:

    env = RandomizedSO101Env()

    try:
        obs, info = env.reset(
            seed=30000,
            options={"xy_mm": [dx, dy]},
        )

        clearance = float(env._clearance_mm())
        contact = env._contact_state()

        # SO101MuJoCoResidualEnv._contact_state()
        # 返回接触统计元组，而不是字典。
        assert isinstance(contact, (tuple, list)), (
            f"UNEXPECTED_CONTACT_TYPE: {type(contact)}"
        )
        assert len(contact) == 4, (
            f"UNEXPECTED_CONTACT_LENGTH: {len(contact)}"
        )

        table, fixed, moving, unexpected = contact

        safe = (
            clearance >= -0.5
            and fixed == 0
            and moving == 0
            and unexpected == 0
        )

        row = {
            "name": name,
            "dx_mm": dx,
            "dy_mm": dy,
            "reset_ok": True,
            "clearance_mm": clearance,
            "contact": contact,
            "safe": safe,
        }

    except Exception as exc:

        row = {
            "name": name,
            "dx_mm": dx,
            "dy_mm": dy,
            "reset_ok": False,
            "safe": False,
            "error": repr(exc),
        }

    finally:
        env.close()

    results.append(row)

    print(
        name,
        "RESET_OK=", row["reset_ok"],
        "SAFE=", row["safe"],
        "ERROR=", row.get("error", "NONE"),
    )

safe_count = sum(
    r["safe"] for r in results
)

output = (
    ROOT
    / "outputs/b395_mujoco/b395_6_boundary"
    / "B395_6_1_RESULTS.json"
)

output.write_text(
    json.dumps(
        {
            "stage": "B395.6.1",
            "safe_positions": safe_count,
            "total_positions": len(results),
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B395.6.1 SUMMARY ==========")
print("TOTAL_POSITIONS:", len(results))
print("SAFE_POSITIONS:", safe_count)
print("UNSAFE_POSITIONS:", len(results) - safe_count)
print("RESULT_FILE:", output)
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.6.1 COMPLETE")
