import math
import time

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


TARGET = {
    "shoulder_pan.pos": -18.10989010989011,
    "shoulder_lift.pos": -96.17582417582418,
    "elbow_flex.pos": 61.494505494505496,
    "wrist_flex.pos": 98.15384615384616,
    "wrist_roll.pos": 11.516483516483516,
    "gripper.pos": 51.06496272630457,
}

SAFE_LIMITS = {
    "shoulder_pan.pos": (-92.6868, 92.6868),
    "shoulder_lift.pos": (-103.85165, 103.85165),
    "elbow_flex.pos": (-94.84066, 94.84066),
    "wrist_flex.pos": (-98.53297, 98.53297),
    "wrist_roll.pos": (-165.74176, 165.74176),
    "gripper.pos": (0.0, 100.0),
}

MOVE_TIME = 4.0
STEPS = 80


def validate_pose(pose):
    for key, value in pose.items():
        if not math.isfinite(value):
            raise RuntimeError(f"{key}: non-finite value")

        lo, hi = SAFE_LIMITS[key]

        if not (lo <= value <= hi):
            raise RuntimeError(
                f"{key}: {value:.4f} outside safe range "
                f"[{lo:.4f}, {hi:.4f}]"
            )


cfg = SOFollowerRobotConfig(
    port="/dev/ttyACM1",
    id="my_so101_follower",
    disable_torque_on_disconnect=False,
)

robot = SOFollower(cfg)

try:
    robot.connect()

    obs = robot.get_observation()

    start = {
        key: float(obs[key])
        for key in TARGET
    }

    validate_pose(start)
    validate_pose(TARGET)

    print("===== START -> TARGET =====")

    for key in TARGET:
        delta = TARGET[key] - start[key]
        print(
            f"{key}: "
            f"{start[key]:+.4f} -> {TARGET[key]:+.4f} "
            f"delta={delta:+.4f}"
        )

    print("\n===== MOVING TO FIXED START POSE =====")

    for step in range(1, STEPS + 1):
        alpha = step / STEPS

        action = {
            key: start[key] + alpha * (TARGET[key] - start[key])
            for key in TARGET
        }

        validate_pose(action)

        robot.send_action(action)

        time.sleep(MOVE_TIME / STEPS)

    final_obs = robot.get_observation()

    print("\n===== FINAL POSE =====")

    for key in TARGET:
        final_value = float(final_obs[key])
        error = final_value - TARGET[key]

        print(
            f"{key}: "
            f"{final_value:+.4f} "
            f"target={TARGET[key]:+.4f} "
            f"error={error:+.4f}"
        )

    print("\nFIXED START POSE: DONE")

finally:
    if robot.is_connected:
        robot.disconnect()
