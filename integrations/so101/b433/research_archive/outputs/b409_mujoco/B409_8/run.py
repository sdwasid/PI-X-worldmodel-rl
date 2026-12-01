#!/usr/bin/env python3
"""B409.8 offline terminal state fix with positive and negative regression.
Requires generated B409.7.4 episode scripts / reports on user's Ubuntu computer.
No robot access; never edits source or XML.
"""
import os, sys, re, json, hashlib, subprocess, math
from pathlib import Path

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root = Path.cwd()
base = root / 'outputs/b409_mujoco'
src = base / 'B409_7_4'
out = base / 'B409_8'
out.mkdir(parents=True, exist_ok=True)
scene = base / 'B409_4/scene_b409_bin1_physical.xml'
EXPECTED = '36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert scene.is_file() and hashlib.sha256(scene.read_bytes()).hexdigest() == EXPECTED

# No motion-control changes: correct terminal state at final simulated frame
# only when full-duration physical evidence is present.
insert = '''    # B409.8: terminal physical completion gate; never changes an actuator command.
    # Requires 10 consecutive end-of-run frames of bilateral opposing contact,
    # actual object lift, no support contact, and bounded measured slip.
    if gripper_latched and b611_phase == "LIFT":
        b8_current_good = (
            bool(fixed_hit and moving_hit)
            and bool(b7_opposing_now)
            and not bool(support_hit)
            and relative_slip_mm is not None
            and np.isfinite(relative_slip_mm)
            and 0.0 <= float(relative_slip_mm) <= B611_MAX_SLIP_MM
        )
        b8_stable_tail = (b8_stable_tail + 1) if b8_current_good else 0
        b8_final_rise_mm = (
            1000.0 * (float(object_xyz[2]) - float(b611_lift_start_object_z))
            if b611_lift_start_object_z is not None and np.isfinite(object_xyz[2])
            else float("nan")
        )
        if (
            step + 1 == len(actions)
            and b8_stable_tail >= 10
            and b611_abort_reason is None
            and b611_lift_progress >= B611_LIFT_HEIGHT_M - 1e-6
            and np.isfinite(b8_final_rise_mm)
            and b8_final_rise_mm >= 50.0
            and max_relative_slip_mm <= B611_MAX_SLIP_MM
            and bool(b7_plan_ok)
            and bool(b7_latch_geometry_ok)
        ):
            b611_phase = "COMPLETE"
            b8_terminal_verified = True
'''


def metrics(d):
    rows = d['records']
    latch = d.get('gripper_latch_step')
    lift = next((r['step'] for r in rows if r.get('b611_phase') in ('LIFT','COMPLETE')), None)
    final = rows[-1]
    if lift is None:
        rise = None
    else:
        origin = next(r for r in rows if r['step'] == lift)
        rise = 1000.0 * (float(final['object_xyz'][2])-float(origin['object_xyz'][2]))
    tail = rows[-10:]
    stable = all(
        bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact'))
        and bool(r.get('b7_opposing_contact'))
        and not bool(r.get('support_contact'))
        and isinstance(r.get('relative_slip_mm'), (int,float))
        and math.isfinite(r['relative_slip_mm'])
        and 0 <= r['relative_slip_mm'] <= 5.0
        for r in tail
    )
    return {
        'latch_step': latch, 'first_lift_step': lift,
        'final_phase': d.get('b611_phase'),
        'abort': d.get('b611_abort_reason'),
        'final_object_rise_mm': rise,
        'max_object_rise_mm': d.get('b611_max_object_rise_mm'),
        'max_slip_mm': d.get('max_relative_slip_mm'),
        'lift_command_mm': d.get('b611_lift_progress_mm'),
        'last10_physical_contact_stable': stable,
        'verified': bool(d.get('b611_guarded_lift_verified')),
        'b8_terminal_verified': bool(d.get('b8_terminal_verified',False)),
    }

rows=[]
for label, offset in [('YM2',-2),('YM4',-4)]:
    original_script = src / f'B409_7_4_EP56_{label}.py'
    original_report = src / label / 'EP56/B409_7_4_EP56.json'
    assert original_script.is_file() and original_report.is_file(), f'MISSING_B74_{label}'
    orig_hash=hashlib.sha256(original_script.read_bytes()).hexdigest()
    s=original_script.read_text()
    anchor='b611_phase = "APPROACH"'
    assert s.count(anchor)==1, f'INIT_ANCHOR_{label}_{s.count(anchor)}'
    s=s.replace(anchor,'b8_stable_tail = 0\nb8_terminal_verified = False\n'+anchor,1)
    anchor='    b611_phase_counts[b611_phase] = ('
    assert s.count(anchor)==1, f'STATE_ANCHOR_{label}_{s.count(anchor)}'
    s=s.replace(anchor,insert+'\n'+anchor,1)
    anchor='report["b611_phase"] = b611_phase'
    assert s.count(anchor)==1, f'REPORT_ANCHOR_{label}_{s.count(anchor)}'
    s=s.replace(anchor,'''report["b8_terminal_verified"] = bool(b8_terminal_verified)
report["b8_final_stable_frames"] = int(b8_stable_tail)
report["b8_completion_rule"] = "FINAL_FRAME_10_STABLE_BOTH_OPPOSING_NO_SUPPORT_RISE50_SLIP5_LIFT60"
'''+anchor,1)
    target=out/label/'EP56'
    target.mkdir(parents=True,exist_ok=True)
    s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{target}")',s,count=1,flags=re.M)
    assert n==1,f'OUT_ANCHOR_{label}'
    old=f'report_path = OUT / "B409_7_4_EP56.json"'
    assert s.count(old)==1, f'REPORT_PATH_ANCHOR_{label}'
    s=s.replace(old,'report_path = OUT / "B409_8_EP56.json"',1)
    dst=out/f'B409_8_EP56_{label}.py'
    compile(s,str(dst),'exec');dst.write_text(s)
    log=out/f'{label}.log'
    env=os.environ.copy();env['ACTIVE_SCALE']='0.0';env.pop('HARDWARE_APPROVED',None);env['B386_EXPECTED_HASH']=EXPECTED
    print(f'RUN: EP56 {label} (terminal state only; physical dynamics unchanged)',flush=True)
    with log.open('w') as f:
        proc=subprocess.run([sys.executable,'-u',str(dst)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    assert hashlib.sha256(original_script.read_bytes()).hexdigest()==orig_hash,'SOURCE_MODIFIED'
    actual=target/'B409_8_EP56.json'
    if proc.returncode or not actual.is_file():
        print(f'EXECUTION_FAIL {label} EXIT={proc.returncode}')
        print('\n'.join(log.read_text(errors='replace').splitlines()[-25:]))
        rows.append({'offset_y_mm':offset,'execution':'FAIL'})
        continue
    before=json.loads(original_report.read_text());after=json.loads(actual.read_text())
    m0=metrics(before);m1=metrics(after)
    assert len(after['records'])==359 and after.get('finite') is True
    # This patch must not alter ANY physical record: allow phase/terminal changes only.
    numerical_keys=['object_xyz','relative_slip_mm','jaw_gap_mm','actual_deg','target_deg','fixed_pad_contact','moving_pad_contact','support_contact','b7_opposing_contact']
    for old,new in zip(before['records'],after['records']):
        for k in numerical_keys:
            if old.get(k)!=new.get(k):
                raise AssertionError(f'PHYSICAL_TRAJECTORY_CHANGED_{label}_STEP_{old["step"]}_{k}')
    good=(m1['final_phase']=='COMPLETE' and m1['verified'] and m1['b8_terminal_verified'])
    row={'offset_y_mm':offset,'execution':'PASS','physical_trajectory_unchanged':True,
         'baseline':m0,'patched':m1,'complete_pass':good,'report':str(actual)}
    rows.append(row)
    print('CASE:',json.dumps(row,ensure_ascii=False),flush=True)
assert hashlib.sha256(scene.read_bytes()).hexdigest()==EXPECTED
by_offset={r['offset_y_mm']:r for r in rows}
regression_ok=(len(rows)==2 and all(r.get('execution')=='PASS' for r in rows)
               and by_offset[-2]['complete_pass'] and not by_offset[-4]['complete_pass'])
summary={'stage':'B409.8','results':rows,'positive_and_negative_regression_pass':regression_ok,
         'physical_trajectory_unchanged':all(r.get('physical_trajectory_unchanged') for r in rows),
         'original_sources_modified':False,'xml_modified':False,
         'active_scale':0.0,'robot_connected':False,'torque_enabled':False}
p=out/'B409_8_FINAL.json';p.write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print('========== B409.8 FINAL ==========',flush=True)
print('EXECUTION_PASS:',sum(r.get('execution')=='PASS' for r in rows),'/2',flush=True)
print('YM2_COMPLETE_PASS:',by_offset.get(-2,{}).get('complete_pass'),flush=True)
print('YM4_COMPLETE_PASS:',by_offset.get(-4,{}).get('complete_pass'),flush=True)
print('POSITIVE_NEGATIVE_REGRESSION_PASS:',regression_ok,flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',p,flush=True)
if not regression_ok:
    raise SystemExit('B409_8_REGRESSION_FAIL')
