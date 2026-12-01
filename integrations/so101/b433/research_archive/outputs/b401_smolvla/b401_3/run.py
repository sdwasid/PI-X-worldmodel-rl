import os
import sys
import json
from pathlib import Path
import numpy as np
assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert os.environ.get('SO101_HARDWARE_APPROVED') == '0'
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'outputs/b399_safety/b399_4'))
from unified_action import UnifiedActionAdapter, ActionSchema, SafetyEnvelope, SafetyReject, JOINT_NAMES, JOINT_UNITS
OUT = ROOT / 'outputs/b401_smolvla/b401_3'
schema = ActionSchema(names=JOINT_NAMES, units=JOINT_UNITS)
envelope = SafetyEnvelope(lower=(-100.0, -100.0, -100.0, -100.0, -100.0, 0.0), upper=(100.0, 100.0, 100.0, 100.0, 100.0, 100.0), max_step=(5.0, 5.0, 5.0, 5.0, 5.0, 5.0), mode='OFFLINE_TEST_ONLY')
guard = UnifiedActionAdapter(envelope)
initial = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float64)
guard.initialize('SMOLVLA', initial, schema)
checks = {}
print('========== B401.3 SAFETY LATCH TEST ==========')
valid = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 51.0], dtype=np.float64)
try:
    guard.validate('SMOLVLA', valid, schema)
    checks['valid_action_accepted'] = True
except SafetyReject:
    checks['valid_action_accepted'] = False
print('VALID_ACTION_ACCEPTED:', checks['valid_action_accepted'])
guard.update_measured_state(valid)
checks['measured_state_update_called'] = True
print('MEASURED_STATE_UPDATE_CALLED:', True)
invalid = np.array([1.0, 12.0, 1.0, 1.0, 1.0, 51.0], dtype=np.float64)
try:
    guard.validate('SMOLVLA', invalid, schema)
    checks['invalid_action_rejected'] = False
except SafetyReject:
    checks['invalid_action_rejected'] = True
print('INVALID_ACTION_REJECTED:', checks['invalid_action_rejected'])
try:
    guard.validate('SMOLVLA', valid, schema)
    checks['latched_action_rejected'] = False
except SafetyReject:
    checks['latched_action_rejected'] = True
print('LATCHED_ACTION_REJECTED:', checks['latched_action_rejected'])
guard.reset()
guard.initialize('SMOLVLA', initial, schema)
try:
    guard.validate('SMOLVLA', valid, schema)
    checks['reset_restores_validation'] = True
except SafetyReject:
    checks['reset_restores_validation'] = False
print('RESET_RESTORES_VALIDATION:', checks['reset_restores_validation'])
passed = all(checks.values())
report = {'stage': 'B401.3', 'checks': checks, 'offline_safety_latch_pass': passed, 'real_robot_state_used': False, 'simulation_stepped': False, 'action_units_verified': False, 'gripper_mapping_verified': False, 'hardware_deployment_allowed': False, 'active_scale': 0.0}
path = OUT / 'B401_3_REPORT.json'
path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print()
print('========== B401.3 FINAL ==========')
print('OFFLINE_SAFETY_LATCH_PASS:', passed)
print('REAL_ROBOT_STATE_USED: False')
print('SIMULATION_STEPPED: False')
print('ACTIVE_SCALE: 0.0')
print('HARDWARE_DEPLOYMENT_ALLOWED: False')
print('REPORT:', path)
assert passed, 'B401.3 SAFETY TEST FAILED'
