
import unittest
from pathlib import Path

from offline_unified_wrapper import (
    MemoryRobot,
    Limits,
    Telemetry,
    SafetyStop,
)

from offline_real_joint_atomic import load_real_joint_guard

from hx30hm_status65_decoder import (
    decode_status65,
    Status65Error,
    FAULT_BITS,
)

from offline_hx30hm_integrated import (
    HX30HMIntegratedOfflineWrapper,
)


JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

# Synthetic calibration. NOT real-robot calibration.
CALIBRATION = {
    name: {
        "range_min": 1000,
        "range_max": 3000,
    }
    for name in JOINTS
}

# Synthetic thresholds. NOT approved hardware values.
LIMITS = Limits(500, 500, 50, 9, 13)


class TestHX30HMIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        source = (
            Path.home()
            / "Downloads/lerobot061-src/src/lerobot/"
            "rollout/joint_limit_guard.py"
        )

        Guard = load_real_joint_guard(source)
        cls.guard_class = Guard

    def setUp(self):
        self.robot = MemoryRobot()

        joint_guard = self.guard_class(CALIBRATION)

        self.wrapper = HX30HMIntegratedOfflineWrapper(
            self.robot,
            LIMITS,
            joint_guard,
        )

        self.action = {
            "shoulder_pan.pos": 0.0,
            "gripper.pos": 20.0,
        }

    def test_normal_status(self):
        result = decode_status65(0)
        self.assertFalse(result.is_fault)

        self.wrapper.send_action(self.action)
        self.assertEqual(len(self.robot.sent), 1)

    def test_all_six_vendor_fault_bits(self):
        for bit, name in FAULT_BITS.items():
            with self.subTest(bit=bit):

                self.setUp()

                self.robot.telemetry = Telemetry(
                    0, 0, 25, 12, 1 << bit
                )

                with self.assertRaisesRegex(
                    SafetyStop, name
                ):
                    self.wrapper.send_action(
                        self.action
                    )

                self.assertEqual(self.robot.sent, [])
                self.assertTrue(
                    self.wrapper.fault_latched
                )

    def test_combined_faults(self):
        result = decode_status65(0b00101100)

        self.assertEqual(
            result.faults,
            (
                "TEMPERATURE_FAULT",
                "CURRENT_FAULT",
                "OVERLOAD_FAULT",
            ),
        )

    def test_unknown_bit6(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 64
        )

        with self.assertRaisesRegex(
            SafetyStop, "UNKNOWN_STATUS_BITS"
        ):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_unknown_bit7(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 128
        )

        with self.assertRaisesRegex(
            SafetyStop, "UNKNOWN_STATUS_BITS"
        ):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_invalid_status(self):
        for value in (
            None, True, -1, 256,
            1.5, "0",
        ):
            with self.subTest(value=value):
                with self.assertRaises(
                    Status65Error
                ):
                    decode_status65(value)

    def test_fault_latch(self):
        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 8
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.robot.telemetry = Telemetry(
            0, 0, 25, 12, 0
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_joint_limit_still_active(self):
        with self.assertRaises(SafetyStop):
            self.wrapper.send_action({
                "shoulder_pan.pos": 150,
                "gripper.pos": 20,
            })

        self.assertEqual(self.robot.sent, [])

    def test_overcurrent_still_active(self):
        self.robot.telemetry = Telemetry(
            0, 501, 25, 12, 0
        )

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_telemetry_failure(self):
        self.robot.read_error = True

        with self.assertRaises(SafetyStop):
            self.wrapper.send_action(self.action)

        self.assertEqual(self.robot.sent, [])

    def test_no_real_robot_accepted(self):
        with self.assertRaises(TypeError):
            HX30HMIntegratedOfflineWrapper(
                object(), LIMITS,
                self.guard_class(CALIBRATION),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
