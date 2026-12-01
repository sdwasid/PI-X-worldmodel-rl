import ast
import copy
import hashlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("outputs/safety_diagnostics")
CANDIDATE = ROOT / "wrapper_integration/robot_wrapper_candidate.py"
ORIGINAL = ROOT / "wrapper_integration/robot_wrapper_original.py"
GUARD_DIR = ROOT / "overload_candidate"

REAL = Path.home() / (
    "Downloads/lerobot061-src/src/lerobot/rollout/robot_wrapper.py"
)
PPO = Path.home() / (
    "Downloads/lerobot061-src/src/lerobot/rollout/residual_control.py"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(ORIGINAL) == sha(REAL), "BLOCK: Real Wrapper changed"

tree = ast.parse(PPO.read_text(encoding="utf-8"))
scales = [
    ast.literal_eval(n.value)
    for n in tree.body
    if isinstance(n, ast.Assign)
    for t in n.targets
    if isinstance(t, ast.Name) and t.id == "ACTIVE_SCALE"
]
assert scales == [0.0], "BLOCK: ACTIVE_SCALE != 0.0"

tree = ast.parse(CANDIDATE.read_text(encoding="utf-8"))
cls = next(
    n for n in tree.body
    if isinstance(n, ast.ClassDef)
    and n.name == "ThreadSafeRobot"
)

names = {
    "send_action",
    "send_action_checked",
    "_so101_unified_safety_gate",
}

selected = [
    copy.deepcopy(n)
    for n in cls.body
    if isinstance(n, ast.FunctionDef) and n.name in names
]

assert len(selected) == 3

module = ast.Module(
    body=[
        ast.ClassDef(
            name="IsolatedWrapper",
            bases=[],
            keywords=[],
            body=selected,
            decorator_list=[],
        )
    ],
    type_ignores=[],
)

ast.fix_missing_locations(module)

sys.path.insert(0, str(GUARD_DIR.resolve()))

namespace = {
    "Any": object,
    "Lock": threading.Lock,
}

exec(compile(module, "<isolated-wrapper>", "exec"), namespace)
Wrapper = namespace["IsolatedWrapper"]


class FakeBus:
    def read(self, register, motor, **kwargs):
        values = {
            "Present_Load": 10,
            "Present_Current": 10,
            "Present_Temperature": 30,
            "Present_Voltage": 12,
        }
        if register not in values:
            raise RuntimeError(f"Unexpected register: {register}")
        return values[register]


class FakeRobot:
    def __init__(self):
        self.bus = FakeBus()
        self.robot_type = "so101_follower"
        self.commands = []
        self.active = 0
        self.max_active = 0

    def send_action(self, action):
        self.active += 1
        self.max_active = max(self.max_active, self.active)

        try:
            time.sleep(0.001)
            self.commands.append(action)
            return action
        finally:
            self.active -= 1


def make_wrapper():
    obj = object.__new__(Wrapper)

    obj._robot = FakeRobot()
    obj._lock = threading.Lock()

    obj._so101_offline_mode = True
    obj._so101_mock_telemetry = {
        "load": 10,
        "current": 10,
        "temperature": 30,
    }

    from overload_guard import OverloadLimits

    obj._so101_mock_limits = OverloadLimits(
        max_load=100,
        max_current=100,
        max_temperature=60,
    )

    obj._validate_joint_limits_locked = lambda action: None

    return obj


def expect_block(obj, method):
    before = len(obj._robot.commands)

    try:
        method({"gripper.pos": 50})
    except Exception as exc:
        print("BLOCKED:", type(exc).__name__, str(exc))
    else:
        raise AssertionError("Safety bypass detected")

    assert len(obj._robot.commands) == before


print("========== 1. 双入口正常并发 ==========")

obj = make_wrapper()

with ThreadPoolExecutor(max_workers=8) as pool:
    futures = [
        pool.submit(
            obj.send_action if i % 2 == 0 else obj.send_action_checked,
            {"gripper.pos": 50},
        )
        for i in range(100)
    ]

    for future in futures:
        future.result(timeout=10)

assert len(obj._robot.commands) == 100
assert obj._robot.max_active == 1

print("NORMAL_CONCURRENT: PASS")
print("MOCK_COMMANDS:", len(obj._robot.commands))
print("MAX_ACTIVE_SENDS:", obj._robot.max_active)


print("\n========== 2. 离线过载锁存 ==========")

obj = make_wrapper()
obj._so101_mock_telemetry["load"] = 200

expect_block(obj, obj.send_action)
expect_block(obj, obj.send_action_checked)

obj._so101_mock_telemetry["load"] = 10

expect_block(obj, obj.send_action)
expect_block(obj, obj.send_action_checked)

print("FAULT_LATCH_RECOVERY_BLOCK: PASS")


print("\n========== 3. 遥测缺失 ==========")

obj = make_wrapper()
obj._so101_mock_telemetry = None

expect_block(obj, obj.send_action)
expect_block(obj, obj.send_action_checked)

print("MISSING_TELEMETRY: PASS")


print("\n========== 4. 物理模式拒绝 ==========")

obj = make_wrapper()
obj._so101_offline_mode = False

expect_block(obj, obj.send_action)
expect_block(obj, obj.send_action_checked)

print("PHYSICAL_MODE_BLOCK: PASS")



print("\n========== 5. 并发底层发送异常 ==========")

obj = make_wrapper()

original_send = obj._robot.send_action
counter = {"value": 0}

def failing_send(action):
    counter["value"] += 1

    if counter["value"] == 1:
        raise RuntimeError("Simulated dispatch failure")

    return original_send(action)

obj._robot.send_action = failing_send

with ThreadPoolExecutor(max_workers=8) as pool:
    futures = [
        pool.submit(
            obj.send_action if i % 2 == 0 else obj.send_action_checked,
            {"gripper.pos": 50},
        )
        for i in range(30)
    ]

    blocked = 0

    for future in futures:
        try:
            future.result(timeout=10)
        except Exception:
            blocked += 1

assert blocked == 30, (
    f"Expected 30 blocked calls, got {blocked}"
)

assert len(obj._robot.commands) == 0, (
    "Safety bypass: command sent after dispatch failure"
)

print("DISPATCH_FAILURE_BLOCK: PASS")
print("BLOCKED_CALLS:", blocked)
print("MOCK_COMMANDS_SENT:", len(obj._robot.commands))


print("\n========== 6. 最终结果 ==========")


print("REAL_SOURCE_UNCHANGED:", sha(ORIGINAL) == sha(REAL))
print("ACTIVE_SCALE:", scales)
print("REAL_ROBOT_CONNECTED: NO")
print("REAL_ROBOT_COMMANDS_SENT: 0")
print("STATUS: ISOLATED CANDIDATE CONCURRENCY PASS")
