import os
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

assert os.environ.get("ACTIVE_SCALE") == "0.0"

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

positions = [0.0, 0.2, -0.3, 0.1, 0.0, 0.5]

rclpy.init()

node = Node("b378_joint_direct_test")

received = []

def callback(msg):
    received.append(msg)

publisher = node.create_publisher(
    JointState,
    "/b378_joint_states",
    10,
)

subscriber = node.create_subscription(
    JointState,
    "/b378_joint_states",
    callback,
    10,
)

result = False

try:
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:
        msg = JointState()

        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = names
        msg.position = positions
        msg.velocity = [0.0] * 6
        msg.effort = [0.0] * 6

        publisher.publish(msg)

        rclpy.spin_once(node, timeout_sec=0.2)

        if received:
            data = received[-1]

            if (
                data.name == names
                and list(data.position) == positions
                and len(data.velocity) == 6
                and len(data.effort) == 6
            ):
                result = True
                break

    print("========== B378.5 DIRECT TEST ==========")
    print("PUBLISHED_JOINTS:", len(names))
    print("RECEIVED_MESSAGES:", len(received))
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

    if result:
        print("B378.5_JOINT_STATE_PASS")
    else:
        print("B378.5_JOINT_STATE_FAIL")

finally:
    node.destroy_node()
    rclpy.shutdown()

raise SystemExit(0 if result else 1)
