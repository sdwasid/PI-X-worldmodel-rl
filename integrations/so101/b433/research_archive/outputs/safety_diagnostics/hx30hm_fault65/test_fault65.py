
import unittest
from fault65_candidate import HX30HMFaultGuard, ServoSafetyError


class TestHX30HMFault65(unittest.TestCase):

    def test_normal(self):
        guard = HX30HMFaultGuard()
        self.assertTrue(guard.check(0))
        self.assertFalse(guard.fault_latched)

    def test_each_bit(self):
        for bit in range(8):
            with self.subTest(bit=bit):
                guard = HX30HMFaultGuard()
                with self.assertRaises(ServoSafetyError):
                    guard.check(1 << bit)
                self.assertTrue(guard.fault_latched)

    def test_combined_faults(self):
        for value in (3, 7, 15, 127, 255):
            with self.subTest(value=value):
                guard = HX30HMFaultGuard()
                with self.assertRaises(ServoSafetyError):
                    guard.check(value)

    def test_invalid_inputs(self):
        for value in (
            None, True, False, -1, 256,
            1.5, "0", float("nan"), float("inf")
        ):
            with self.subTest(value=value):
                guard = HX30HMFaultGuard()
                with self.assertRaises(ServoSafetyError):
                    guard.check(value)

    def test_fault_latch(self):
        guard = HX30HMFaultGuard()

        with self.assertRaises(ServoSafetyError):
            guard.check(1)

        with self.assertRaises(ServoSafetyError):
            guard.check(0)

        self.assertTrue(guard.fault_latched)

    def test_communication_failure(self):
        guard = HX30HMFaultGuard()

        with self.assertRaises(ServoSafetyError):
            guard.communication_failure()

        self.assertTrue(guard.fault_latched)

        with self.assertRaises(ServoSafetyError):
            guard.check(0)

    def test_register_metadata(self):
        self.assertEqual(HX30HMFaultGuard.REGISTER, 65)
        self.assertEqual(HX30HMFaultGuard.LENGTH, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
