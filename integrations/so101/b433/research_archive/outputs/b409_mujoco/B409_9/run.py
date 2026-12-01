#!/usr/bin/env python3
"""B409.9: five-episode offline generalization evaluation.
Reuses the B409.8 YM2 generated simulator verbatim except episode id, print/report metadata, and output path.
No hardware; source and scene remain unchanged. EP56 replay must match B409.8 regression.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root = Path.cwd()
base = root / 'outputs/b409_mujoco'
out = base / 'B409_9'
out.mkdir(parents=True, exist_ok=True)
source = base / 'B409_8/B409_8_EP56_YM2.py'
reference = base / 'B409_8/YM2/EP56/B409_8_EP56.json'
scene = base / 'B409_4/scene_b409_bin1_physical.xml'
EXPECTED = '36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert source.is_file() and reference.is_file(), 'B409_8_SUCCESS_BASELINE_MISSING'
assert scene.is_file() and hashlib.sha256(scene.read_bytes()).hexdigest() == EXPECTED, 'SCENE_HASH_MISMATCH'
src_original = source.read_text()
src_digest = hashlib.sha256(source.read_bytes()).hexdigest()
ref = json.loads(reference.read_text())
assert ref.get('b8_terminal_verified') is True and ref.get('b611_phase') == 'COMPLETE', 'B409_8_SUCCESS_BASELINE_NOT_VERIFIED'

# This is an evaluation of the *same* frozen controller under five demonstration states.
# Hold object offset fixed at -2 mm for comparability; no per-episode tuning.
assert re.search(r'OBJECT_OFFSET_LOCAL_MM\s*=\s*np\.array\(\s*\[0\.0,\s*-2\.0,\s*0\.0\]', src_original)

def patch_once(s, old, new, label):
    count = s.count(old)
    if count != 1:
        raise AssertionError(f'{label}: EXPECTED_ONE_ANCHOR_GOT_{count}')
    return s.replace(old, new, 1)

def safe_num(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None

def get_first(rows, phase):
    return next((r.get('step') for r in rows if r.get('b611_phase') == phase), None)

def evaluate(report):
    rows = report.get('records', [])
    if not rows: return {'execution': 'FAIL', 'failure': 'EMPTY_RECORDS'}
    final = rows[-1]
    first_lift = next((r for r in rows if r.get('b611_phase') in ('LIFT', 'COMPLETE')), None)
    final_rise = 1000.0 * (float(final['object_xyz'][2]) - float(first_lift['object_xyz'][2])) if first_lift else None
    tail = rows[-10:]
    last10 = (len(tail) == 10 and all(
        bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact'))
        and bool(r.get('b7_opposing_contact'))
        and not bool(r.get('support_contact'))
        and safe_num(r.get('relative_slip_mm')) is not None
        and 0.0 <= float(r['relative_slip_mm']) <= 5.0
        for r in tail))
    no_abort = report.get('b611_abort_reason') is None and all(r.get('b611_phase') != 'ABORT' for r in rows)
    verified = (report.get('b611_phase') == 'COMPLETE'
        and report.get('b611_guarded_lift_verified') is True
        and report.get('b8_terminal_verified') is True
        and no_abort and last10 and final_rise is not None and final_rise >= 50.0
        and safe_num(report.get('max_relative_slip_mm')) is not None
        and float(report['max_relative_slip_mm']) <= 5.0
        and safe_num(report.get('b611_lift_progress_mm')) is not None
        and float(report['b611_lift_progress_mm']) >= 59.9)
    return {
        'execution': 'PASS' if report.get('finite') is True and len(rows) == 359 else 'FAIL',
        'plan_feasible': report.get('b7_plan_ok'),
        'plan_error_mm': (report.get('b7_plan') or {}).get('cost'),
        'align_step': report.get('b7_align_reached_step'),
        'latch_step': report.get('gripper_latch_step'),
        'latch_geometry_ok': report.get('b7_latch_geometry_ok'),
        'first_lift_step': first_lift['step'] if first_lift else None,
        'first_abort_step': get_first(rows, 'ABORT'),
        'final_phase': report.get('b611_phase'),
        'abort_reason': report.get('b611_abort_reason'),
        'object_rise_mm': safe_num(report.get('b611_max_object_rise_mm')),
        'final_object_rise_from_lift_mm': final_rise,
        'max_slip_mm': safe_num(report.get('max_relative_slip_mm')),
        'last_10_stable': last10,
        'lift_progress_mm': safe_num(report.get('b611_lift_progress_mm')),
        'complete_pass': bool(verified),
    }

cases = []
for ep in (0, 18, 37, 56, 74):
    label = f'EP{ep:02d}'
    code = src_original
    code = patch_once(code, 'indices = np.flatnonzero(eps == 56)', f'indices = np.flatnonzero(eps == {ep})', 'EP_SELECT')
    code = patch_once(code, 'print("EPISODE: 56")', f'print("EPISODE: {ep}")', 'EP_PRINT')
    code = patch_once(code, '"episode": 56,', f'"episode": {ep},', 'EP_REPORT')
    target = out / label
    target.mkdir(parents=True, exist_ok=True)
    code, n = re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$', f'OUT = Path("{target}")', code, count=1, flags=re.M)
    assert n == 1, 'OUT_PATH_ANCHOR_FAIL'
    code = patch_once(code, 'report_path = OUT / "B409_8_EP56.json"', f'report_path = OUT / "B409_9_{label}.json"', 'REPORT_FILENAME')
    script = out / f'B409_9_{label}.py'
    compile(code, str(script), 'exec')
    script.write_text(code)
    log = out / f'{label}.log'
    env = os.environ.copy()
    env.pop('HARDWARE_APPROVED', None)
    env['ACTIVE_SCALE'] = '0.0'
    env['B386_EXPECTED_HASH'] = EXPECTED
    print(f'RUN {label} OFFSET_Y=-2mm (frozen B409.8 controller)', flush=True)
    with log.open('w') as f:
        proc = subprocess.run([sys.executable, '-u', str(script)], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
    report_file = target / f'B409_9_{label}.json'
    if proc.returncode != 0 or not report_file.is_file():
        case = {'episode': ep, 'execution': 'FAIL', 'error': f'SIMULATION_EXIT={proc.returncode}', 'log': str(log)}
        print(f'{label} ERROR LOG TAIL:\n' + '\n'.join(log.read_text(errors='replace').splitlines()[-20:]), flush=True)
    else:
        report = json.loads(report_file.read_text())
        case = {'episode': ep, 'offset_y_mm': -2, **evaluate(report), 'report': str(report_file)}
        if ep == 56:
            keys = ['object_xyz', 'relative_slip_mm', 'jaw_gap_mm', 'actual_deg', 'target_deg', 'fixed_pad_contact', 'moving_pad_contact', 'support_contact', 'b7_opposing_contact', 'b611_phase']
            a, b = ref.get('records', []), report.get('records', [])
            same = len(a) == len(b) and all(all(x.get(k) == y.get(k) for k in keys) for x, y in zip(a, b))
            case['frozen_ep56_replay_equal'] = same
            if not same:
                case['complete_pass'] = False
                case['error'] = 'EP56_FROZEN_BASELINE_REPLAY_CHANGED'
        print('CASE:', json.dumps(case, ensure_ascii=False), flush=True)
    cases.append(case)
    assert hashlib.sha256(scene.read_bytes()).hexdigest() == EXPECTED, 'SCENE_CHANGED'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == src_digest, 'B409_8_SOURCE_CHANGED'

summary = {
    'stage': 'B409.9', 'episode_set': [0, 18, 37, 56, 74], 'fixed_object_offset_local_y_mm': -2,
    'execution_pass': sum(c.get('execution') == 'PASS' for c in cases),
    'complete_pass': sum(c.get('complete_pass') is True for c in cases),
    'ep56_baseline_replay_equal': next((c.get('frozen_ep56_replay_equal') for c in cases if c['episode'] == 56), False),
    'cases': cases, 'scene_sha256': EXPECTED, 'original_source_modified': False, 'xml_modified': False,
    'active_scale': 0.0, 'real_robot_connection': False, 'torque_enable': False,
    'limitations': ['All episodes use one fixed -2mm object-local Y offset.', 'No real robot test.', 'Five offline episodes are not statistical proof of generalization.']
}
result = out / 'B409_9_FINAL.json'
result.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print('\n========== B409.9 FINAL ==========', flush=True)
print('EXECUTION_PASS:', summary['execution_pass'], '/5', flush=True)
print('GRASP_LIFT_PASS:', summary['complete_pass'], '/5', flush=True)
print('EP56_BASELINE_REPLAY_EQUAL:', summary['ep56_baseline_replay_equal'], flush=True)
print('ORIGINAL_SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO', flush=True)
print('RESULT_JSON:', result, flush=True)
if summary['execution_pass'] != 5 or summary['ep56_baseline_replay_equal'] is not True:
    raise SystemExit('B409_9_BATCH_OR_BASELINE_REGRESSION_FAIL')
