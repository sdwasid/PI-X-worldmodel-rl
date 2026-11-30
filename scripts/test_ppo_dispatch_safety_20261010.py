import numpy as np
from lerobot.rollout.residual_control import (
    ACTIVE_SCALE,
    apply_residual,
)

JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


class MockRobot:
    def __init__(self):
        self.commands = []

    def send_action(self, action):
        self.commands.append(action)


def validate_action(action):
    if set(action) != set(JOINT_KEYS):
        raise ValueError("Invalid joint keys")

    values = np.asarray(
        [action[k] for k in JOINT_KEYS],
        dtype=np.float64,
    )

    if values.shape != (6,):
        raise ValueError("Invalid action shape")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite robot action")

    return action


def safe_dispatch(robot, act_action, candidate_residual):
    """离线安全发送规则的原型，不代表当前 core.py 已实现。"""

    validate_action(act_action)

    act_vector = np.asarray(
        [act_action[k] for k in JOINT_KEYS],
        dtype=np.float32,
    )

    final_action, _ = apply_residual(
        act_vector,
        candidate_residual,
    )

    final_dict = {
        k: float(final_action[i])
        for i, k in enumerate(JOINT_KEYS)
    }

    validate_action(final_dict)

    robot.send_action(final_dict)


def run_case(name, act_action, residual, should_send):
    robot = MockRobot()

    try:
        safe_dispatch(robot, act_action, residual)
    except (ValueError, TypeError, OverflowError) as exc:
        print(name, "REJECTED:", type(exc).__name__)

    actual_send = len(robot.commands) > 0

    assert actual_send == should_send, (
        f"{name}: expected send={should_send}, "
        f"got={actual_send}"
    )

    print(
        name,
        "PASS",
        "| COMMANDS:",
        len(robot.commands),
    )


assert ACTIVE_SCALE == 0.0

normal_action = {
    k: float(v)
    for k, v in zip(
        JOINT_KEYS,
        [10, -20, 15, 30, 5, 40],
    )
}

normal_residual = np.array(
    [0.1, -0.2, 0.1, 0.1, 0.05, -0.1],
    dtype=np.float32,
)

print("===== PPO MOCK DISPATCH SAFETY TEST =====")

run_case(
    "NORMAL",
    normal_action,
    normal_residual,
    True,
)

nan_action = dict(normal_action)
nan_action["elbow_flex.pos"] = float("nan")

run_case(
    "ACT_NAN",
    nan_action,
    normal_residual,
    False,
)

inf_action = dict(normal_action)
inf_action["wrist_flex.pos"] = float("inf")

run_case(
    "ACT_INF",
    inf_action,
    normal_residual,
    False,
)

nan_residual = normal_residual.copy()
nan_residual[2] = np.nan

run_case(
    "PPO_NAN",
    normal_action,
    nan_residual,
    False,
)

inf_residual = normal_residual.copy()
inf_residual[3] = np.inf

run_case(
    "PPO_INF",
    normal_action,
    inf_residual,
    False,
)

wrong_keys = dict(normal_action)
wrong_keys.pop("gripper.pos")

run_case(
    "MISSING_JOINT",
    wrong_keys,
    normal_residual,
    False,
)

print()
print("===== ALL MOCK SAFETY TESTS PASSED =====")
print("ACTIVE_SCALE:", ACTIVE_SCALE)
print("REAL ROBOT CONNECTED: NO")
print("REAL ROBOT COMMANDS SENT: NONE")
