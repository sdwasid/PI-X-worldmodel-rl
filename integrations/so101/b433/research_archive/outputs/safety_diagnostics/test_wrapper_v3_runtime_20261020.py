import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
V3 = BASE / "robot_wrapper_production_candidate_v3_OFFLINE_ONLY.py"
EXISTING = BASE / "test_hx30hm_v3_offline.py"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class RuntimeIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.wrapper_module = load_file("so101_v3_runtime", V3)

    def test_checked_dispatch_calls_protected_entry(self):
        wrapper_class = self.wrapper_module.ThreadSafeRobot

        # 不执行构造函数，不创建或连接真实机器人。
        instance = object.__new__(wrapper_class)
        action = {"gripper.pos": 50}
        token = object()

        with patch.object(
            wrapper_class,
            "send_action",
            autospec=True,
            return_value=token,
        ) as protected:
            result = instance.send_action_checked(action)

        protected.assert_called_once_with(instance, action)
        self.assertIs(result, token)

    def test_real_hardware_guard_exists(self):
        source = V3.read_text(encoding="utf-8")
        self.assertIn("HARDWARE_DEPLOYMENT_NOT_AUTHORIZED", source)

    def test_fault_lock_check_exists(self):
        source = V3.read_text(encoding="utf-8")
        self.assertIn("HX30HM_FAULT_LATCHED", source)


def load_tests(loader, standard_tests, pattern):
    suite = unittest.TestSuite()
    suite.addTests(
        loader.loadTestsFromTestCase(RuntimeIntegration)
    )

    # 直接复用现有 MockRobot 动态用例，避免重新写模拟总线。
    old = load_file("so101_existing_v3_tests", EXISTING)
    original = loader.loadTestsFromModule(old)

    keywords = (
        "valid_mock_dispatch",
        "dispatch_fail_latches",
        "real_class_rejected",
        "legacy_latch",
        "read_error",
        "voltage_above_rejected",
        "temp_overlimit",
    )

    def walk(items):
        for item in items:
            if isinstance(item, unittest.TestSuite):
                yield from walk(item)
            else:
                yield item

    selected = [
        case for case in walk(original)
        if any(key in case.id() for key in keywords)
    ]

    if len(selected) != len(keywords):
        raise RuntimeError(
            "已有测试用例不匹配，停止验证；找到："
            + ", ".join(case.id() for case in selected)
        )

    suite.addTests(selected)
    return suite


if __name__ == "__main__":
    unittest.main(verbosity=2)
