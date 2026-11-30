import os
import sys
import time
from pathlib import Path

os.environ["ACTIVE_SCALE"] = "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    os.environ.pop(key, None)

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

HOME = Path.home()

sys.path.insert(
    0,
    str(HOME / "Downloads/lerobot061-src/src"),
)

sys.path.insert(
    0,
    str(HOME / "Projects/SO101-ACT-Residual-PPO/src"),
)

import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

residual_control = load_module(
    "b378_residual_control",
    HOME / "Downloads/lerobot061-src/src/lerobot/rollout/residual_control.py",
)

action_guard = load_module(
    "b378_action_guard",
    HOME / "Projects/SO101-ACT-Residual-PPO/src/so101_residual/action_guard.py",
)

JOINT_KEYS = action_guard.JOINT_KEYS
UnsafeActionError = action_guard.UnsafeActionError
validate_normalized_gripper = action_guard.validate_normalized_gripper

assert residual_control.ACTIVE_SCALE == 0.0
assert os.environ["ACTIVE_SCALE"] == "0.0"

# 模拟 ACT 输出，采用现有项目的角度数值约定
act_action = np.array(
    [0.0, -20.0, 15.0, 30.0, 5.0, 40.0],
    dtype=np.float32,
)

# 模拟 PPO 候选残差
candidate_residual = np.array(
    [0.2, -0.5, 0.3, 0.1, -0.1, 0.2],
    dtype=np.float32,
)

final_action, active_residual = (
    residual_control.apply_residual(
        act_action,
        candidate_residual,
    )
)

assert np.array_equal(final_action, act_action)
assert np.array_equal(
    active_residual,
    np.zeros(6, dtype=np.float32),
)

# 使用现有安全验证模块
action_dict = dict(zip(JOINT_KEYS, final_action.tolist()))

validated = validate_normalized_gripper(action_dict)

assert len(validated) == 6

# 检查异常动作能够被拦截
bad_action = dict(validated)
bad_action["elbow_flex.pos"] = float("nan")

try:
    validate_normalized_gripper(bad_action)
except UnsafeActionError:
    print("NAN_REJECTION_PASS")
else:
    raise AssertionError("NaN was not rejected")

# 将角度转换为 ROS2 JointState 使用的弧度
# 注意：夹爪不进行未经验证的物理单位映射，
# 因此这里只发布前五个旋转关节的 JointState。
joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

joint_positions = np.deg2rad(
    final_action[:5].astype(np.float64)
).tolist()

rclpy.init()

node = Node("b378_ros2_offline_adapter")

received = []

def callback(msg):
    received.append(msg)

publisher = node.create_publisher(
    JointState,
    "/b378_offline_joint_states",
    10,
)

subscriber = node.create_subscription(
    JointState,
    "/b378_offline_joint_states",
    callback,
    10,
)

passed = False

try:
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = joint_names
        msg.position = joint_positions

        publisher.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.2)

        if received:
            data = received[-1]

            if (
                data.name == joint_names
                and len(data.position) == 5
                and np.allclose(
                    data.position,
                    joint_positions,
                    atol=1e-8,
                )
            ):
                passed = True
                break

    print()
    print("========== B378.6.2 RESULT ==========")
    print("ACT_ACTION:", act_action.tolist())
    print("PPO_CANDIDATE:", candidate_residual.tolist())
    print("ACTIVE_RESIDUAL:", active_residual.tolist())
    print("FINAL_EQUALS_ACT:", np.array_equal(final_action, act_action))
    print("ACTION_GUARD_PASS")
    print("ROS2_JOINTS:", len(joint_names))
    print("ROS2_RECEIVED:", len(received))
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("HARDWARE_DISPATCH: DISABLED")

    if passed:
        print("B378.6.2_OFFLINE_ADAPTER_PASS")
    else:
        print("B378.6.2_OFFLINE_ADAPTER_FAIL")

finally:
    node.destroy_node()
    rclpy.shutdown()

sys.exit(0 if passed else 1)
