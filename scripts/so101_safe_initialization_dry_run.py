import json
import math
from pathlib import Path

MOTORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

REPORT = Path(
    "outputs/rl_training/safety_reports/"
    "so101_preflight_real_20261016_183718.json"
)

CALIBRATION = (
    Path.home()
    / ".cache/huggingface/lerobot/calibration/"
    "robots/so_follower/my_so101_follower.json"
)


def main():
    print("========== SO101 SAFE INITIALIZATION ==========")
    print("MODE: OFFLINE DRY RUN")

    if not REPORT.is_file() or not CALIBRATION.is_file():
        raise SystemExit("STOP: Missing required file")

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    calibration = json.loads(
        CALIBRATION.read_text(encoding="utf-8")
    )

    if report.get("mode") != "real":
        raise SystemExit("STOP: Invalid report mode")

    states = report.get("motors")

    if not isinstance(states, list) or len(states) != 6:
        raise SystemExit("STOP: Invalid motor count")

    motor_map = {
        state["name"]: state
        for state in states
        if isinstance(state, dict) and "name" in state
    }

    if set(motor_map) != set(MOTORS):
        raise SystemExit("STOP: Motor names mismatch")

    passed = 0

    for name in MOTORS:
        state = motor_map[name]
        cal = calibration.get(name)

        if not isinstance(cal, dict):
            raise SystemExit(f"STOP: Missing calibration {name}")

        present = state["present"]
        low = state["low"]
        high = state["high"]
        torque = state["torque"]

        if any(
            not isinstance(v, (int, float))
            or isinstance(v, bool)
            or not math.isfinite(v)
            for v in (present, low, high)
        ):
            raise SystemExit(f"STOP: Invalid data {name}")

        if torque != 0:
            raise SystemExit(f"STOP: Torque enabled {name}")

        if not low <= present <= high:
            raise SystemExit(f"STOP: Position outside limits {name}")

        if (
            low != cal.get("range_min")
            or high != cal.get("range_max")
        ):
            raise SystemExit(f"STOP: Calibration mismatch {name}")

        simulated_goal = present

        print()
        print("MOTOR:", name)
        print("PRESENT:", present)
        print("SIMULATED GOAL:", simulated_goal)
        print("SIMULATED DIFFERENCE:", simulated_goal - present)
        print("RESULT: PASS")

        passed += 1

    print()
    print("========== FINAL RESULT ==========")
    print(f"PASSED: {passed}/6")
    print("OFFLINE INITIALIZATION: PASS")
    print("HARDWARE STARTUP AUTHORIZED: NO")
    print("NO ROBOT CONNECTION")
    print("NO MOTOR COMMAND SENT")
    print("NO MOTOR CONFIGURATION CHANGED")
    print("========== DONE ==========")


if __name__ == "__main__":
    main()
