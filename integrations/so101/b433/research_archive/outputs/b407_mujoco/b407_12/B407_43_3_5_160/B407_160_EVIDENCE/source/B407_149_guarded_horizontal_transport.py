#!/usr/bin/env python3
"""B407.149: guarded ORIGINAL-waypoint horizontal dynamics after B407.142 lift. Simulation only."""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'unset HARDWARE_APPROVED'
ROOT = Path('outputs/b407_mujoco/b407_12')
OUT = ROOT/'B407_43_3_5_149'
OUT.mkdir(parents=True, exist_ok=True)
SRC = ROOT/'B407_43_3_5_142/b407_142_MARGIN.py'
REF = ROOT/'B407_43_3_5_142/b407_142_MARGIN.json'
PATH = ROOT/'B407_43_3_5_143/b407_143_horizontal_preflight.json'
PRE = ROOT/'B407_43_3_5_148/b407_148_variable_orientation_path.json'
for p in (SRC, REF, PATH, PRE):
    assert p.is_file(), f'MISSING: {p}'
ref = json.loads(REF.read_text())
path = json.loads(PATH.read_text())
pre = json.loads(PRE.read_text())
sha = ref['scene_hash']
assert path['scene_hash'] == pre['scene_hash'] == sha
assert len(ref['records']) == 359
assert all(bool(r['fixed_pad_contact'] and r['moving_pad_contact']) for r in ref['records'][260:359])
assert pre['results']['ORIGINAL']['all_incremental_segments_pass']
# Only static waypoints, all limits are checked again in the dynamic model.
waypoints = [np.asarray(x['q5_rad'], float) for x in path['outcomes']]
assert len(waypoints) == 5 and all(x.shape==(5,) and np.isfinite(x).all() for x in waypoints)
scene = Path(ref['scene']).expanduser()
assert scene.exists() and hashlib.sha256(scene.read_bytes()).hexdigest() == sha
m = mujoco.MjModel.from_xml_path(str(scene.resolve()))
joint_names = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
for q in waypoints:
    for j,name in enumerate(joint_names):
        jid = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name)
        assert jid >= 0 and m.jnt_limited[jid]
        bounds = m.jnt_range[jid]
        exceed = float(max(bounds[0]-q[j], q[j]-bounds[1],0))
        assert np.degrees(exceed) < 0.01, (name,exceed)
        q[j] = np.clip(q[j],*bounds)
# 4x50 control frames (after unchanged original 359-frame grasp+lift).
EXTRA = 200
code = SRC.read_text()
anchor_loop = 'for step, action in enumerate(actions):'
anchor_ctrl = '    d.ctrl[aids] = ctrl'
anchor_record = '        "object_quaternion": object_quaternion.tolist(),\n\n    })'
for anchor in (anchor_loop,anchor_ctrl,anchor_record):
    assert code.count(anchor)==1, f'UNEXPECTED_BASE_SOURCE_LAYOUT: {anchor}'
assert code.count('B407_43_3_5_142')==1
assert code.count('b407_142_MARGIN.json')==1
code=code.replace(anchor_loop, '''# B407.149: append simulation-only transport control frames.
actions = np.concatenate([actions, np.repeat(actions[-1:], 200, axis=0)],axis=0)
''' + anchor_loop, 1)
patch_ctrl = '''    # B407.149: begin horizontal transport after B407.142 frame 359.
    if step >= 359:
        _t149 = step - 359
        _seg149 = min(_t149 // 50, 3)
        _u149 = float((_t149 % 50 + 1)/50.0)
        _w149 = _u149**3*(10.0-15.0*_u149+6.0*_u149**2)
        _qa149 = _b407149_qs[_seg149]
        _qb149 = _b407149_qs[_seg149+1]
        ctrl[:5] = (1.0-_w149)*_qa149+_w149*_qb149
        ctrl[5] = _b407139_hold[5]
    assert np.isfinite(ctrl).all()
'''
# Initialize waypoints at step 359, once. Start target from frame 359's actual pose to avoid control jump.
init = '''    if step == 359:
        _b407149_qs = [d.qpos[qids[:5]].copy()] + [np.array(x,dtype=float) for x in __B149_WAYPOINTS__]
        _b407149_refpos = None
        _b407149_refrot = None
        _b407149_consecutive_loss = 0
'''.replace('__B149_WAYPOINTS__',repr([v.tolist() for v in waypoints[1:]]))
code=code.replace(anchor_ctrl,init+patch_ctrl+anchor_ctrl,1)
# d state has been stepped and records appended at this point; check the actual state, not commanded pose.
post = '''
    if step >= 359:
        _f149 = d.geom_xpos[fixed_pad_gid].copy()
        _o149 = d.geom_xpos[object_gid].copy()
        _R149 = d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _O149 = d.geom_xmat[object_gid].reshape(3,3).copy()
        _relative_pos149 = _R149.T@(_o149-_f149)
        _relative_rot149 = _R149.T@_O149
        if _b407149_refpos is None:
            _b407149_refpos = _relative_pos149.copy()
            _b407149_refrot = _relative_rot149.copy()
        _slip149 = float(np.linalg.norm(_relative_pos149-_b407149_refpos)*1000.)
        _rot149 = float(np.degrees(Rotation.from_matrix(_b407149_refrot.T@_relative_rot149).magnitude()))
        _ext149 = (np.abs(_O149)@m.geom_size[object_gid,:3])[2]
        _bottom149 = float((_o149[2]-_ext149)*1000)
        _wall149=0.
        for _c149 in contact_pairs:
            _a149,_b149=str(_c149.get('geom1','')),str(_c149.get('geom2',''))
            if _a149.startswith('b386_visual_bin') or _b149.startswith('b386_visual_bin'):
                _wall149=max(_wall149,max(0.,-float(_c149.get('distance_mm',0.))))
        _b407149_consecutive_loss = 0 if fixed_hit and moving_hit else _b407149_consecutive_loss+1
        if (step+1)%25 == 0 or step == 359:
            print('B149_PROGRESS',step+1,'OBJECT_Y',round(float(_o149[1]),5),
                'BOTTOM_MM',round(_bottom149,3),'WALL_MM',round(_wall149,4),
                'BOTH',bool(fixed_hit and moving_hit),'SLIP_MM',round(_slip149,3),
                'REL_ROT_DEG',round(_rot149,3),flush=True)
        _stop149 = None
        if _wall149 > .1: _stop149 = 'BIN_GT_0_1MM'
        elif _bottom149 < 128.: _stop149='OBJECT_BOTTOM_LT_128MM'
        elif _b407149_consecutive_loss >= 2: _stop149='BOTH_CONTACT_LOSS_2_FRAMES'
        elif _slip149 > 5.: _stop149='LOCAL_SLIP_GT_5MM'
        elif _rot149 > 10.: _stop149='LOCAL_ROT_GT_10DEG'
        if _stop149:
            print('B149_GUARD_STOP',step+1,_stop149,flush=True)
            break
'''
# Rotation import only for evaluated dynamic slip, not for hardware.
code=code.replace('import mujoco\n','import mujoco\nfrom scipy.spatial.transform import Rotation\n',1) if 'import mujoco\n' in code else code
assert 'from scipy.spatial.transform import Rotation' in code
code=code.replace(anchor_record,anchor_record+post,1)
code=code.replace('B407_43_3_5_142','B407_43_3_5_149',1)
code=code.replace('b407_142_MARGIN.json','b407_149_ORIGINAL.json',1)
ast.parse(code)
DST = OUT/'b407_149_ORIGINAL.py'
RESULT = OUT/'b407_149_ORIGINAL.json'
if DST.exists(): assert DST.read_text()==code,'GENERATED_SCRIPT_DIFFERENT'
else: DST.write_text(code)
assert not RESULT.exists(),f'RESULT_EXISTS_DO_NOT_OVERWRITE: {RESULT}'
print('========== B407.149 SETUP ==========',flush=True)
print('SOURCE: B407.142_MARGIN, FIRST_359_FRAMES_UNCHANGED',flush=True)
print('TRANSPORT_FRAMES: 360..559',flush=True)
print('ROUTE: ORIGINAL BIN2_TO_BIN1 Y_DIRECTION; TARGET_BIN_NOT_CONFIRMED',flush=True)
print('GUARDS: BIN>0.1mm / OBJECT_BOTTOM<128mm / TWO_PAD_LOSS>=2 / LOCAL_SLIP>5mm / LOCAL_ROT>10deg',flush=True)
env = dict(os.environ)
env['B386_EXPECTED_HASH'] = sha
LOG = OUT/'b407_149_ORIGINAL.log'
with LOG.open('w') as f:
    completed = subprocess.run([sys.executable,'-u',str(DST)],env=env,stdout=f,stderr=subprocess.STDOUT)
print('SIMULATION_EXIT:',completed.returncode,flush=True)
print('LOG_TAIL:')
print('\n'.join(LOG.read_text().splitlines()[-35:]))
if completed.returncode: raise SystemExit(completed.returncode)
assert RESULT.is_file(),f'RESULT_MISSING:{RESULT}'
run = json.loads(RESULT.read_text())
assert run['scene_hash']==sha
rows = run['records']; assert 359 <= len(rows) <= 559
# Verify that the original grip+lift has really been retained.
for k in (70,175,220,260,300,359):
    a,b=ref['records'][k-1],rows[k-1]
    assert np.allclose(a['actual_deg'],b['actual_deg'],atol=1e-5),f'BASELINE_CHANGED_FRAME_{k}'
    assert np.allclose(a['object_xyz'],b['object_xyz'],atol=1e-7),f'BASELINE_OBJECT_CHANGED_FRAME_{k}'
transport = rows[359:]
wallmax = 0.
for row in transport:
    for c in row.get('all_contact_pairs',[]):
        a,b=str(c.get('geom1','')),str(c.get('geom2',''))
        if a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin'):
            wallmax=max(wallmax,max(0.,-float(c.get('distance_mm',0))))
both=sum(bool(r['fixed_pad_contact'] and r['moving_pad_contact']) for r in transport)
last=rows[-1]
result={
    'stage':'B407.149', 'scene_hash':sha,'frames':len(rows),
    'transport_frames':len(transport), 'early_stop':len(rows)<559,
    'object_xyz_last':last['object_xyz'],
    'target_bin_confirmed':False,
    'both_frames_transport':both,
    'max_bin_pen_mm':round(wallmax,6),
    'full_transport_certified':False,'task_success_certified':False,
    'real_robot_connection':False,'torque_enable':False,'active_scale':0.0
}
summary=OUT/'b407_149_summary.json'
summary.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('========== B407.149 FINAL ==========',flush=True)
for k,v in result.items(): print(k.upper()+':',v,flush=True)
print('RESULT_JSON:',summary,flush=True)
print('B407.149 COMPLETE',flush=True)
