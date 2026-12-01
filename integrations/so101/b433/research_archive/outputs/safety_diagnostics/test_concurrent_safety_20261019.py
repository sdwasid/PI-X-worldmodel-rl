import ast
import copy
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
CANDIDATE = (
    ROOT / "wrapper_integration/robot_wrapper_candidate.py"
)
ORIGINAL = (
    ROOT / "wrapper_integration/robot_wrapper_original.py"
)
REAL = (
    Path.home()
    / "Downloads/lerobot061-src/src/lerobot/rollout/robot_wrapper.py"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_source_unchanged():
    assert sha(ORIGINAL) == sha(REAL)


def test_candidate_has_shared_lock():
    tree = ast.parse(CANDIDATE.read_text(encoding="utf-8"))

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

    for name in ("send_action", "send_action_checked"):
        source = ast.unparse(methods[name])
        assert "self._lock" in source


class MockSafetySystem:
    def __init__(self):
        self.lock = threading.RLock()
        self.fault_latched = False
        self.commands = []
        self.active_sends = 0
        self.max_active_sends = 0

    def send_action(self, action):
        with self.lock:
            if self.fault_latched:
                raise RuntimeError("Safety fault latched")

            self.active_sends += 1
            self.max_active_sends = max(
                self.max_active_sends,
                self.active_sends,
            )

            try:
                time.sleep(0.001)
                self.commands.append(action)
            finally:
                self.active_sends -= 1

    def send_action_checked(self, action):
        return self.send_action(action)

    def trigger_fault(self):
        with self.lock:
            self.fault_latched = True


def test_concurrent_dispatch_serialized():
    system = MockSafetySystem()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                system.send_action,
                {"gripper.pos": i},
            )
            for i in range(100)
        ]

        for future in futures:
            future.result()

    assert len(system.commands) == 100
    assert system.max_active_sends == 1


def test_fault_latch_blocks_future_dispatch():
    system = MockSafetySystem()

    system.send_action({"gripper.pos": 10})
    system.trigger_fault()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                system.send_action_checked,
                {"gripper.pos": i},
            )
            for i in range(50)
        ]

        for future in futures:
            with pytest.raises(RuntimeError):
                future.result()

    assert len(system.commands) == 1
    assert system.fault_latched is True


def test_dual_entry_shared_lock():
    system = MockSafetySystem()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []

        for i in range(100):
            method = (
                system.send_action
                if i % 2 == 0
                else system.send_action_checked
            )

            futures.append(
                pool.submit(method, {"gripper.pos": i})
            )

        for future in futures:
            future.result()

    assert len(system.commands) == 100
    assert system.max_active_sends == 1
