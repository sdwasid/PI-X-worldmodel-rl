
import unittest

from offline_unified_wrapper import (
    Limits,
    MemoryRobot,
    SafetyStop,
    Telemetry,
)
from offline_joint_integrated import OfflineJointIntegratedWrapper


MOCK_LIMITS = Limits(
    500, 500, 50, 9, 13
)


class FakeJointValidator:
    """Synthetic validator used only to test interface and order."""

    def __init__(self, reject=False):
        self.reject = reject
        self.calls = 0

    def validate(self, action):
        self.calls += 1
        if self.reject:
            raise ValueError("Simulated joint limit violation")


class TestJointIntegration(unittest.TestCase):

    def setUp(self):
        self.robot = MemoryRobot()
        self.validator = FakeJointValidator()
        self.wrapper = OfflineJointIntegratedWrapper(
            self.robot, MOCK_LIMITS, self.validator
        )
        self.action = {"gripper.pos": 20.0}

    def test_normal(self):
        self.wrapper.send_action(self.action)
        self.assertEqual(self.validator.calls, 1)
        self.assertEqual(len(self.robot.sent), 1)

    def test_missing_joint_guard_blocks(self):
        wrapper = OfflineJointIntegratedWrapper(
            self.robot, MOCK_LIMITS
        )
        with self.assertRaises(SafetyStop):
            wrapper.send_action(self.action)
        self.assertEqual(self.robot.sent, [])
        self.assertTrue(wrapper.fault_latched)

    def test_joint_failure_blocks(self):
        self.validator.reject = True
        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)
        self.assertEqual(self.robot.sent, [])
        self.assertTrue(self.wrapper.fault_latched)

    def test_status65_blocks(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 1
        )
        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)
        self.assertEqual(self.robot.sent, [])

    def test_missing_limits_blocks(self):
        wrapper = OfflineJointIntegratedWrapper(
            self.robot, None, self.validator
        )
        with self.assertRaises(SafetyStop):
            wrapper.send_action(self.action)
        self.assertEqual(self.robot.sent, [])

    def test_latched_fault_blocks_recovery(self):
        self.validator.reject = True
        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.validator.reject = False

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_checked_entry_uses_same_guard(self):
        self.wrapper.send_action_checked(self.action)
        self.assertEqual(self.validator.calls, 1)
        self.assertEqual(len(self.robot.sent), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
