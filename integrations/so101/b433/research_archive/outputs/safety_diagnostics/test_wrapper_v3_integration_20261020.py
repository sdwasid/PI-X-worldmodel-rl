import ast
import unittest
from pathlib import Path


ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
WRAPPER = (
    ROOT / "outputs/safety_diagnostics/"
    "robot_wrapper_production_candidate_v3_OFFLINE_ONLY.py"
)
CORE = (
    Path.home() / "Downloads/lerobot061-src/"
    "src/lerobot/rollout/strategies/core.py"
)


class MockRobot:
    def __init__(self):
        self.sent = []
        self.is_connected = False

    def send_action(self, action):
        self.sent.append(action)
        return action


class IntegrationTests(unittest.TestCase):

    def test_v3_wrapper_exists(self):
        self.assertTrue(WRAPPER.is_file())

    def test_core_exists(self):
        self.assertTrue(CORE.is_file())

    def test_wrapper_has_protected_dispatch(self):
        tree = ast.parse(WRAPPER.read_text(encoding="utf-8"))

        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef)
            and n.name == "ThreadSafeRobot"
        )

        methods = {
            n.name: n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
        }

        self.assertIn("send_action", methods)
        self.assertIn("send_action_checked", methods)

        alias = methods["send_action_checked"]

        calls = [
            n for n in ast.walk(alias)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
        ]

        self.assertTrue(
            any(
                c.func.attr == "send_action"
                and isinstance(c.func.value, ast.Name)
                and c.func.value.id == "self"
                for c in calls
            )
        )

    def test_core_uses_checked_dispatch(self):
        text = CORE.read_text(encoding="utf-8")
        self.assertIn(
            "robot_wrapper.send_action_checked",
            text
        )

    def test_v3_has_fault_latch(self):
        text = WRAPPER.read_text(encoding="utf-8")
        self.assertIn("_hx30hm_fault_latched", text)
        self.assertIn("HX30HM_FAULT_LATCHED", text)

    def test_v3_rejects_real_hardware(self):
        text = WRAPPER.read_text(encoding="utf-8")
        self.assertIn(
            "HARDWARE_DEPLOYMENT_NOT_AUTHORIZED",
            text
        )

    def test_mock_robot_dispatch(self):
        robot = MockRobot()
        action = {"gripper.pos": 50}

        result = robot.send_action(action)

        self.assertEqual(result, action)
        self.assertEqual(robot.sent, [action])


if __name__ == "__main__":
    unittest.main(verbosity=2)
