import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()

assert os.environ.get("ACTIVE_SCALE") == "0.0"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

from randomized_env import RandomizedSO101Env

OUT = ROOT / "outputs/b396_mujoco/b396_4_position_preflight"
OUT.mkdir(parents=True, exist_ok=True)

positions = [10, 11, 12, 13, 14, 15]

results = []

print("========== B396.4 POSITION PREFLIGHT ==========")

env = RandomizedSO101Env(
    x_range_mm=(10.0, 15.0),
    y_range_mm=(0.0, 0.0),
)

try:
    print("X_RANGE:", env.x_range_mm)
    print("Y_RANGE:", env.y_range_mm)

    for x in positions:
        record = {
            "requested_x_mm": x,
            "requested_y_mm": 0.0,
        }

        try:
            obs, info = env.reset(
                seed=30000,
                options={"xy_mm": [float(x), 0.0]},
            )

            dx = float(info["dx_mm"])
            dy = float(info["dy_mm"])

            assert abs(dx - x) < 1e-6
            assert abs(dy) < 1e-6

            record.update({
                "safe_reset": True,
                "actual_x_mm": dx,
                "actual_y_mm": dy,
                "attempts": info.get("attempts"),
            })

            print(
                f"X_PLUS_{x}: PASS "
                f"DX={dx:.3f}mm DY={dy:.3f}mm"
            )

        except Exception as exc:
            record.update({
                "safe_reset": False,
                "error": str(exc),
            })

            print(
                f"X_PLUS_{x}: FAIL "
                f"{type(exc).__name__}: {exc}"
            )

        results.append(record)

finally:
    env.close()

safe_count = sum(
    int(r["safe_reset"]) for r in results
)

summary = {
    "total_positions": len(results),
    "safe_positions": safe_count,
    "results": results,
    "active_scale": 0.0,
    "training_started": False,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B396_4_RESULTS.json"

path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print()
print("========== B396.4 SUMMARY ==========")
print(f"SAFE_POSITIONS: {safe_count}/{len(results)}")
print("RESULT_FILE:", path)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")

if safe_count == len(results):
    print("B396.4 PREFLIGHT PASS")
else:
    print("B396.4 PREFLIGHT INCOMPLETE")
