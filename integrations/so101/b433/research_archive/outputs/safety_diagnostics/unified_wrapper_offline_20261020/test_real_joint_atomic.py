
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from offline_unified_wrapper import (
    Limits,
    MemoryRobot,
    SafetyStop,
    Telemetry,
)

from offline_real_joint_atomic import (
    AtomicOfflineWrapper,
    load_real_joint_guard,
)


JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

# Synthetic calibration for offline testing only.
SYNTHETIC_CALIBRATION = {
    name: {"range_min": 1000, "range_max": 3000}
    for name in JOINT_NAMES
}

# Synthetic thresholds: NEVER deploy to hardware.
MOCK_LIMITS = Limits(500, 500, 50, 9, 13)


class TestRealJointAtomic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        source = (
            Path.home()
            / "Downloads/lerobot061-src/src/lerobot/"
              "rollout/joint_limit_guard.py"
        )

        cls.GuardClass = load_real_joint_guard(source)

    def setUp(self):
        self.robot = MemoryRobot()
        self.joint_guard = self.GuardClass(
            SYNTHETIC_CALIBRATION
        )

        self.wrapper = AtomicOfflineWrapper(
            self.robot,
            MOCK_LIMITS,
            self.joint_guard,
        )

        self.action = {
            "shoulder_pan.pos": 0.0,
            "gripper.pos": 20.0,
        }

    def assert_blocked(self):
        self.assertEqual(self.robot.sent, [])
        self.assertTrue(self.wrapper.fault_latched)

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_normal(self):
        self.wrapper.send_action(self.action)
        self.assertEqual(len(self.robot.sent), 1)

    def test_joint_limit_rejected(self):
        bad = {
            "shoulder_pan.pos": 150.0,
            "gripper.pos": 20.0,
        }

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(bad)

        self.assert_blocked()

    def test_gripper_range_rejected(self):
        with self.assertRaises(SafetyStop):
            self.wrapper.send_action({"gripper.pos": 101})

        self.assert_blocked()

    def test_unknown_joint_rejected(self):
        with self.assertRaises(SafetyStop):
            self.wrapper.send_action({"unknown.pos": 0})

        self.assert_blocked()

    def test_status65_fault(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 1
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()

    def test_overload(self):
        self.robot.telemetry = Telemetry(
            -501, 0, 25, 12, 0
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()

    def test_overcurrent(self):
        self.robot.telemetry = Telemetry(
            0, 501, 25, 12, 0
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()

    def test_overtemperature(self):
        self.robot.telemetry = Telemetry(
            0, 0, 51, 12, 0
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()

    def test_telemetry_failure(self):
        self.robot.read_error = True

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()

    def test_missing_limits(self):
        self.wrapper = AtomicOfflineWrapper(
            self.robot,
            None,
            self.joint_guard,
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()

    def test_checked_entry(self):
        self.wrapper.send_action_checked(self.action)
        self.assertEqual(len(self.robot.sent), 1)

    def test_concurrent_normal_dispatch(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(
                    self.wrapper.send_action,
                    self.action.copy(),
                )
                for _ in range(32)
            ]

            for future in futures:
                future.result()

        self.assertEqual(len(self.robot.sent), 32)

    def test_concurrent_latched_failure(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 1
        )

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(
                    self.wrapper.send_action,
                    self.action.copy(),
                )
                for _ in range(32)
            ]

            for future in futures:
                with self.assertRaises(SafetyStop):
                    future.result()

        self.assertEqual(self.robot.sent, [])
        self.assertTrue(self.wrapper.fault_latched)

    def test_dispatch_failure_latches(self):
        self.robot.send_error = True

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assert_blocked()


if __name__ == "__main__":
    unittest.main(verbosity=2)
