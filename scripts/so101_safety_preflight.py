import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path("outputs/rl_training")
REPORT_DIR = ROOT / "safety_reports"

MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

TEMP_LIMIT = 45
POSITION_MARGIN = 150


@dataclass
class MotorState:
    name: str
    torque: int
    mode: int
    present: int
    goal: int
    low: int
    high: int
    temperature: int


def check_motor(m):
    errors = []

    if m.torque != 0:
        errors.append("Torque is not disabled")

    if m.mode != 0:
        errors.append("Unexpected operating mode")

    if m.low >= m.high:
        errors.append("Invalid position limits")

    if not (
        m.low + POSITION_MARGIN
        < m.present
        < m.high - POSITION_MARGIN
    ):
        errors.append("Insufficient position margin")

    if m.temperature > TEMP_LIMIT:
        errors.append("Temperature above test threshold")

    return errors


def simulated_states():
    return [
        MotorState(
            name=name,
            torque=0,
            mode=0,
            present=2000,
            goal=0,
            low=1000,
            high=3000,
            temperature=35,
        )
        for name in MOTORS
    ]


def read_real_states():
    from lerobot.robots.so_follower.config_so_follower import (
        SOFollowerRobotConfig,
    )
    from lerobot.robots.so_follower.so_follower import (
        SOFollower,
    )

    cfg = SOFollowerRobotConfig(
        port="/dev/ttyACM1",
        id="my_so101_follower",
        use_degrees=True,
        disable_torque_on_disconnect=False,
    )

    robot = SOFollower(cfg)
    bus = robot.bus

    def read(register, motor):
        return int(
            bus.read(
                register,
                motor,
                normalize=False,
                num_retry=1,
            )
        )

    states = []

    try:
        bus.connect(handshake=False)

        if not bus.is_connected:
            raise RuntimeError("Motor bus not connected")

        for motor in MOTORS:
            states.append(
                MotorState(
                    name=motor,
                    torque=read("Torque_Enable", motor),
                    mode=read("Operating_Mode", motor),
                    present=read("Present_Position", motor),
                    goal=read("Goal_Position", motor),
                    low=read("Min_Position_Limit", motor),
                    high=read("Max_Position_Limit", motor),
                    temperature=read(
                        "Present_Temperature", motor
                    ),
                )
            )

    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
            print("Serial connection closed")

    return states


def save_report(mode, states, results, status):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    path = REPORT_DIR / (
        f"so101_preflight_{mode}_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "mode": mode,
        "status": status,
        "temperature_threshold": TEMP_LIMIT,
        "position_margin": POSITION_MARGIN,
        "motors": [
            {
                **asdict(state),
                "errors": results[state.name],
                "passed": not results[state.name],
            }
            for state in states
        ],
    }

    path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nREPORT SAVED:", path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("offline", "real"),
        default="offline",
    )

    args = parser.parse_args()

    print("========== SO101 SAFETY PREFLIGHT ==========")
    print("MODE:", args.mode)

    if args.mode == "offline":
        states = simulated_states()
    else:
        print("REAL MODE: READ ONLY")
        states = read_real_states()

    results = {}

    for state in states:
        errors = check_motor(state)
        results[state.name] = errors

        print()
        print("MOTOR:", state.name)
        print("Torque:", state.torque)
        print("Mode:", state.mode)
        print("Present:", state.present)
        print("Goal:", state.goal)
        print("Limits:", state.low, state.high)
        print("Temperature:", state.temperature)
        print(
            "Minimum margin:",
            min(
                state.present - state.low,
                state.high - state.present,
            ),
        )

        if errors:
            print("RESULT: STOP")

            for error in errors:
                print("REASON:", error)
        else:
            print("RESULT: PASS")

    passed = sum(
        not errors for errors in results.values()
    )

    status = (
        "PASS"
        if passed == 6 and len(states) == 6
        else "STOP"
    )

    print("\n========== FINAL RESULT ==========")
    print(f"Passed: {passed}/{len(states)}")
    print("STATUS:", status)

    save_report(
        args.mode,
        states,
        results,
        status,
    )

    print("\nNO MOTOR COMMAND SENT")
    print("NO MOTOR CONFIGURATION CHANGED")
    print("========== CHECK COMPLETE ==========")

    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - fail closed on unexpected preflight errors
        print(
            "STOP: PREFLIGHT ERROR:",
            type(exc).__name__,
            str(exc),
        )
        sys.exit(1)
