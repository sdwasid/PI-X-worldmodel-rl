import ast
import copy
import hashlib
import importlib.util
import sys
import threading
from pathlib import Path

root = Path("outputs/safety_diagnostics")
candidate = root / "wrapper_integration/robot_wrapper_candidate.py"
original = root / "wrapper_integration/robot_wrapper_original.py"
guard_path = root / "overload_candidate/overload_guard.py"

real = (
    Path.home()
    / "Downloads/lerobot061-src/src/lerobot/rollout/robot_wrapper.py"
)

ppo = (
    Path.home()
    / "Downloads/lerobot061-src/src/lerobot/rollout/residual_control.py"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(original) == sha(real), "Real Wrapper changed"

tree = ast.parse(ppo.read_text(encoding="utf-8"))
scales = [
    ast.literal_eval(node.value)
    for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "ACTIVE_SCALE"
        for t in node.targets
    )
]
assert scales == [0.0], "ACTIVE_SCALE must remain 0.0"

spec = importlib.util.spec_from_file_location(
    "overload_guard", guard_path
)
guard_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guard_module
spec.loader.exec_module(guard_module)

tree = ast.parse(candidate.read_text(encoding="utf-8"))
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

namespace = {}

for name in (
    "send_action",
    "send_action_checked",
    "_so101_unified_safety_gate",
):
    method = copy.deepcopy(methods[name])
    method.decorator_list = []
    method.returns = None

    for arg in (
        method.args.posonlyargs
        + method.args.args
        + method.args.kwonlyargs
    ):
        arg.annotation = None

    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)

    exec(compile(module, "<mock>", "exec"), namespace)


class MockBus:
    def read(self, register, motor, **kwargs):
        values = {
            "Present_Load": 10,
            "Present_Current": 10,
            "Present_Temperature": 30,
            "Present_Voltage": 12,
        }
        if register not in values:
            raise RuntimeError(f"Unknown register: {register}")
        return values[register]


class MockRobot:
    robot_type = "so101_follower"

    def __init__(self):
        self.bus = MockBus()
        self.commands = []

    def send_action(self, action):
        self.commands.append(action)
        return action


class MockWrapper:
    send_action = namespace["send_action"]
    send_action_checked = namespace["send_action_checked"]
    _so101_unified_safety_gate = namespace[
        "_so101_unified_safety_gate"
    ]

    def __init__(self, telemetry, limits, offline=True):
        self._robot = MockRobot()
        self._lock = threading.RLock()
        self._so101_offline_mode = offline
        self._so101_mock_telemetry = telemetry
        self._so101_mock_limits = limits
        self._joint_limit_ok = True

    def _validate_joint_limits_locked(self, action):
        if not self._joint_limit_ok:
            raise RuntimeError("Mock joint limit exceeded")


LIMITS = guard_module.OverloadLimits(
    max_load=100,
    max_current=100,
    max_temperature=45,
)

NORMAL = {
    "load": 10,
    "current": 10,
    "temperature": 30,
}

OVERLOAD = {
    "load": 10000,
    "current": 10,
    "temperature": 30,
}

ACTION = {"gripper.pos": 50}

results = []


def run_case(name, telemetry, limits, offline, expect_sent):
    for entry in ("send_action", "send_action_checked"):
        wrapper = MockWrapper(telemetry, limits, offline)

        error = None

        try:
            getattr(wrapper, entry)(ACTION)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        sent = len(wrapper._robot.commands)
        passed = sent == expect_sent and (
            (error is None) if expect_sent == 1
            else (error is not None)
        )

        results.append(passed)

        print(
            f"{name}/{entry}: "
            f"{'PASS' if passed else 'FAIL'} "
            f"| sent={sent} error={error}"
        )


print("========== SO101 双入口回归测试 ==========")

run_case("NORMAL", NORMAL, LIMITS, True, 1)
run_case("OVERLOAD", OVERLOAD, LIMITS, True, 0)
run_case("MISSING_TELEMETRY", None, LIMITS, True, 0)
run_case("MISSING_LIMITS", NORMAL, None, True, 0)
run_case("PHYSICAL_MODE", NORMAL, LIMITS, False, 0)

print("\n========== 最终结果 ==========")
print(f"PASSED: {sum(results)}/{len(results)}")
print("REAL_SOURCE_UNCHANGED:", sha(original) == sha(real))
print("ACTIVE_SCALE:", scales[0])
print("PATCH_INSTALLED: NO")
print("REAL_ROBOT_COMMANDS_SENT: 0")

if not all(results):
    print("STATUS: REGRESSION FAILED")
    raise SystemExit(1)

print("STATUS: DUAL ENTRY MOCK REGRESSION PASS")
