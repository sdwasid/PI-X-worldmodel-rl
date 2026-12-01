
import unittest

from offline_unified_wrapper import (
    Limits,
    MemoryRobot,
    SafetyStop,
    Telemetry,
    UnifiedSafetyWrapper,
)


# Synthetic values for in-memory tests ONLY.
# NOT vendor-approved hardware limits.
MOCK_LIMITS = Limits(
    max_load=500,
    max_current=500,
    max_temperature=50,
    min_voltage=9,
    max_voltage=13,
)


class TestUnifiedWrapper(unittest.TestCase):

    def setUp(self):
        self.robot = MemoryRobot()
        self.guard = UnifiedSafetyWrapper(
            self.robot, MOCK_LIMITS
        )
        self.action = {"gripper.pos": 20.0}

    def blocked(self):
        self.assertEqual(self.robot.sent, [])
        self.assertTrue(self.guard.fault_latched)

        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_normal_dispatch(self):
        self.guard.send_action(self.action)
        self.assertEqual(len(self.robot.sent), 1)

    def test_missing_limits_fail_closed(self):
        self.guard = UnifiedSafetyWrapper(self.robot)
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_status65_each_bit(self):
        for bit in range(8):
            with self.subTest(bit=bit):
                self.setUp()
                self.robot.telemetry = Telemetry(
                    0, 0, 25, 12, 1 << bit
                )
                with self.assertRaises(SafetyStop):
                    self.guard.send_action(self.action)
                self.blocked()

    def test_overload(self):
        self.robot.telemetry = Telemetry(
            501, 0, 25, 12, 0
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_overcurrent(self):
        self.robot.telemetry = Telemetry(
            0, 501, 25, 12, 0
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_overtemperature(self):
        self.robot.telemetry = Telemetry(
            0, 0, 51, 12, 0
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_telemetry_failure(self):
        self.robot.read_error = True
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_dispatch_failure(self):
        self.robot.send_error = True
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_invalid_action(self):
        with self.assertRaises(SafetyStop):
            self.guard.send_action(
                {"gripper.pos": float("nan")}
            )
        self.blocked()

    def test_checked_alias(self):
        self.guard.send_action_checked(self.action)
        self.assertEqual(len(self.robot.sent), 1)

    def test_invalid_telemetry(self):
        self.robot.telemetry = Telemetry(
            float("nan"), 0, 25, 12, 0
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_invalid_status_type(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, True
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_negative_load_magnitude(self):
        self.robot.telemetry = Telemetry(
            -501, 0, 25, 12, 0
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_voltage_out_of_range(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 8, 0
        )
        with self.assertRaises(SafetyStop):
            self.guard.send_action(self.action)
        self.blocked()

    def test_real_robot_rejected(self):
        with self.assertRaises(TypeError):
            UnifiedSafetyWrapper(object(), MOCK_LIMITS)


if __name__ == "__main__":
    unittest.main()
