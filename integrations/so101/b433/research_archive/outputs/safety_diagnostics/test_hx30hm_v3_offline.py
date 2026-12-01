"""Offline-only simulated tests; no LeRobot hardware imports or connections."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

lerobot = types.ModuleType('lerobot')
robots = types.ModuleType('lerobot.robots')
robots.Robot = type('Robot', (), {})
lerobot.robots = robots
sys.modules['lerobot'] = lerobot
sys.modules['lerobot.robots'] = robots

path = Path(__file__).with_name('robot_wrapper_production_candidate_v3_OFFLINE_ONLY.py')
spec = importlib.util.spec_from_file_location('hx30hm_v3_offline', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Bus:
    def __init__(self, data=None, fail=None):
        self.data = dict(data or {})
        self.fail = fail
        self.calls = []
    def read(self, key, motor, normalize=False):
        assert motor == 'gripper' and normalize is False
        self.calls.append(key)
        if self.fail == key:
            raise OSError('test read error')
        return self.data[key]

class _HX30HMOfflineMockRobot:
    robot_type = 'so101_follower'
    def __init__(self, data=None, fail=None):
        self.bus = Bus(data, fail)
        self.sent = []
        self.raise_on_send = False
    def send_action(self, action):
        self.sent.append(action)
        if self.raise_on_send:
            raise OSError('test send fail')
        return 'MOCK_ONLY'

BASE = dict(Present_Load=400, Present_Current=500, Present_Temperature=25, Present_Voltage=120, Status=0)
LIMITS = dict(max_load=900, max_current=1500, max_temperature=60, min_voltage=9.0, max_voltage=12.6)

def wrap(data=None, limits=None, fail=None):
    robot = _HX30HMOfflineMockRobot(data if data is not None else BASE, fail)
    wrapper = mod.ThreadSafeRobot(robot)
    wrapper._hx30hm_approved_limits = dict(LIMITS if limits is None else limits)
    wrapper._validate_joint_limits_locked = lambda action: None  # mock-only injection
    return wrapper, robot

class OfflineTests(unittest.TestCase):
    def test_valid_mock_dispatch(self):
        w, r = wrap()
        self.assertEqual(w.send_action({'x': 0}), 'MOCK_ONLY')
        self.assertEqual(len(r.sent), 1)
        self.assertEqual(len(r.bus.calls), 5)
    def test_both_entrypoints(self):
        w, r = wrap()
        self.assertEqual(w.send_action_checked({}), 'MOCK_ONLY')
        self.assertEqual(len(r.sent), 1)
    def test_voltage_conversion_120_12v(self):
        w,r = wrap(data={**BASE, 'Present_Voltage': 120}, limits={**LIMITS,'min_voltage':11.9,'max_voltage':12.1})
        self.assertEqual(w.send_action({}), 'MOCK_ONLY')
    def test_voltage_below_rejected(self):
        self.reject(data={**BASE,'Present_Voltage':89}, code='TELEMETRY_LIMIT_EXCEEDED')
    def test_voltage_above_rejected(self):
        self.reject(data={**BASE,'Present_Voltage':127}, code='TELEMETRY_LIMIT_EXCEEDED')
    def test_load_negative_valid(self):
        w,_ = wrap(data={**BASE,'Present_Load':-400})
        self.assertEqual(w.send_action({}), 'MOCK_ONLY')
    def test_load_overlimit(self):
        self.reject(data={**BASE,'Present_Load':-901}, code='TELEMETRY_LIMIT_EXCEEDED')
    def test_load_invalid(self):
        self.reject(data={**BASE,'Present_Load':-1024}, code='INVALID_TELEMETRY:load')
    def test_current_overlimit(self):
        self.reject(data={**BASE,'Present_Current':1501}, code='TELEMETRY_LIMIT_EXCEEDED')
    def test_current_negative(self):
        self.reject(data={**BASE,'Present_Current':-1}, code='INVALID_TELEMETRY:current')
    def test_temp_overlimit(self):
        self.reject(data={**BASE,'Present_Temperature':61}, code='TELEMETRY_LIMIT_EXCEEDED')
    def test_status_each_bit(self):
        for status in (1,2,4,8,16,32,64,128,255):
            with self.subTest(status=status):
                self.reject(data={**BASE,'Status':status}, code='HX30HM_STATUS65_FAULT:')
    def test_bad_status(self):
        self.reject(data={**BASE,'Status':256}, code='INVALID_TELEMETRY:status')
    def test_bool_data(self):
        self.reject(data={**BASE,'Present_Current':True}, code='INVALID_TELEMETRY:current')
    def test_float_data(self):
        self.reject(data={**BASE,'Present_Voltage':120.0}, code='INVALID_TELEMETRY:voltage')
    def test_read_error(self):
        self.reject(fail='Present_Temperature', code='TELEMETRY_READ_FAILED:OSError')
    def test_missing_limits(self):
        self.reject(limits={}, code='HARDWARE_LIMITS_INCOMPLETE')
    def test_invalid_limit_current(self):
        self.reject(limits={**LIMITS,'max_current':6001}, code='INVALID_HARDWARE_LIMIT')
    def test_invalid_limit_voltage(self):
        self.reject(limits={**LIMITS,'max_voltage':13.0}, code='INVALID_HARDWARE_LIMIT')
    def test_legacy_latch(self):
        w,r = wrap(); w._gripper_safety_guard = SimpleNamespace(fault_latched=True)
        with self.assertRaisesRegex(RuntimeError,'LEGACY_GRIPPER_FAULT_LATCHED'): w.send_action({})
        self.assertEqual(r.sent,[])
    def test_dispatch_fail_latches(self):
        w,r = wrap();r.raise_on_send=True
        with self.assertRaisesRegex(RuntimeError,'ACTION_DISPATCH_FAILED:OSError'): w.send_action({})
        self.assertTrue(w._hx30hm_fault_latched)
    def test_real_class_rejected(self):
        class RealRobot:
            robot_type='so101_follower'
            def __init__(self): self.sent=[]
            def send_action(self,a): self.sent.append(a)
        r=RealRobot(); w=mod.ThreadSafeRobot(r)
        w._validate_joint_limits_locked=lambda a:None
        with self.assertRaisesRegex(RuntimeError,'HARDWARE_DEPLOYMENT_NOT_AUTHORIZED'): w.send_action({})
        self.assertEqual(r.sent,[])
    def reject(self, data=None, limits=None, fail=None, code=''):
        w,r=wrap(data,limits,fail)
        with self.assertRaisesRegex(RuntimeError,code): w.send_action({'x':0})
        self.assertEqual(r.sent,[])
        self.assertTrue(w._hx30hm_fault_latched)
        with self.assertRaisesRegex(RuntimeError,'HX30HM_FAULT_LATCHED'):w.send_action({'x':0})
        self.assertEqual(r.sent,[])

if __name__ == '__main__':
    unittest.main(verbosity=2)
