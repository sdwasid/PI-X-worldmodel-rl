#!/usr/bin/env python3
"""B407.152: extend verified 559-frame simulation by 80 frames of +X alignment.
Simulation-only. Generates a copy of B407.149 dynamic code, never edits source/scene.
"""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'unset HARDWARE_APPROVED'
ROOT = Path('outputs/b407_mujoco/b407_12')
OUT = ROOT / 'B407_43_3_5_152'
OUT.mkdir(parents=True, exist_ok=True)
SRC = ROOT / 'B407_43_3_5_149/b407_149_ORIGINAL.py'
BASE = ROOT / 'B407_43_3_5_149/b407_149_ORIGINAL.json'
CAND = ROOT / 'B407_43_3_5_151/b407_151_x_alignment_preflight.json'
GEO = ROOT / 'B407_43_3_5_150/b407_150_bin1_placement_preflight.json'
for p in (SRC, BASE, CAND, GEO):
    assert p.is_file(), f'MISSING: {p}'
base = json.loads(BASE.read_text())
pre = json.loads(CAND.read_text())
geo = json.loads(GEO.read_text())
sha = base['scene_hash']
assert sha == pre['scene_hash'] == geo['scene_hash']
assert len(base['records']) == 559
assert pre['recommended'] is not None
candidate = pre['recommended']
assert candidate['sampled_path_pass'] is True
assert float(candidate['dx_mm']) == 12.0
assert candidate['endpoint_pass'] is True
assert all(base['records'][i]['fixed_pad_contact'] and base['records'][i]['moving_pad_contact'] for i in range(359,559))
scene = Path(base['scene']).expanduser()
assert scene.is_file() and hashlib.sha256(scene.read_bytes()).hexdigest() == sha
m = mujoco.MjModel.from_xml_path(str(scene.resolve()))
qgoal = np.asarray(candidate['q5_rad'], float)
assert qgoal.shape == (5,) and np.isfinite(qgoal).all()
for i,name in enumerate(('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')):
    jid = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name)
    assert jid >= 0 and m.jnt_limited[jid]
    lower,upper = m.jnt_range[jid]
    error = max(lower-qgoal[i],qgoal[i]-upper,0.0)
    assert np.degrees(error) < .01, (name,'EXCEEDS_LIMIT',np.degrees(error))
    qgoal[i] = np.clip(qgoal[i],lower,upper)

source = SRC.read_text()
source_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
loop = 'for step, action in enumerate(actions):'
ctrl_anchor = '    d.ctrl[aids] = ctrl'
record_anchor = '        "object_quaternion": object_quaternion.tolist(),\n\n    })'
for anchor in (loop,ctrl_anchor,record_anchor,'B407_43_3_5_149','b407_149_ORIGINAL.json'):
    assert source.count(anchor) == 1, ('SOURCE_LAYOUT_CHANGED',anchor,source.count(anchor))

# The first 559 action steps remain unchanged. Append an additional 80 control steps.
source = source.replace(loop, '''# B407.152: retain original 559 frames, append 80 micro-alignment frames.
actions = np.concatenate((actions, np.repeat(actions[-1:], 80, axis=0)), axis=0)
''' + loop,1)

ctrl_patch = '''    # B407.152: beginning only at frame 560, move +X via independently preflighted q target.
    if step == 559:
        _b152_start = d.qpos[qids[:5]].copy()
        _b152_goal = np.asarray(__B152_GOAL__,dtype=float)
        _b152_gripper = _b407139_hold[5]
        _b152_ref_pos = None
        _b152_ref_rot = None
        _b152_loss = 0
        print('B152_START_Q_DEG', np.rad2deg(_b152_start).round(4).tolist(),flush=True)
    if step >= 559:
        _u152 = float(np.clip((step-559+1)/80.,0.,1.))
        _w152 = _u152**3*(10.-15.*_u152+6.*_u152**2)
        ctrl[:5] = (1.-_w152)*_b152_start+_w152*_b152_goal
        ctrl[5] = _b152_gripper
    assert np.isfinite(ctrl).all()
'''.replace('__B152_GOAL__',repr(qgoal.tolist()))
source = source.replace(ctrl_anchor,ctrl_patch+ctrl_anchor,1)

# Guard based on the actual post-physics state after each new control frame.
post = '''
    if step >= 559:
        _p152 = d.geom_xpos[fixed_pad_gid].copy()
        _o152 = d.geom_xpos[object_gid].copy()
        _r152 = d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _R152 = d.geom_xmat[object_gid].reshape(3,3).copy()
        _local152 = _r152.T@(_o152-_p152)
        _localR152 = _r152.T@_R152
        if _b152_ref_pos is None:
            _b152_ref_pos = _local152.copy()
            _b152_ref_rot = _localR152.copy()
        _slip152 = float(np.linalg.norm(_local152-_b152_ref_pos)*1000.)
        _rot152 = float(np.degrees(Rotation.from_matrix(_b152_ref_rot.T@_localR152).magnitude()))
        _half152 = np.abs(_R152)@m.geom_size[object_gid,:3]
        _omin152,_omax152=_o152-_half152,_o152+_half152
        _bottom152 = float(_omin152[2]*1000.)
        _bin152 = 0.
        _other152 = 0.
        for _contact152 in contact_pairs:
            _a152 = str(_contact152.get('geom1',''))
            _b152 = str(_contact152.get('geom2',''))
            _pen152 = max(0.,-float(_contact152.get('distance_mm',0)))
            if _a152.startswith('b386_visual_bin') or _b152.startswith('b386_visual_bin'):
                _bin152=max(_bin152,_pen152)
            elif 'b386_object_geom' not in (_a152,_b152):
                _other152=max(_other152,_pen152)
        _b152_loss = 0 if (fixed_hit and moving_hit) else _b152_loss+1
        if (step+1)%10==0 or step==559:
            print('B152_PROGRESS',step+1,'OBJ_X',round(float(_o152[0]),5),
                  'BOTTOM_MM',round(_bottom152,3),'BOTH',bool(fixed_hit and moving_hit),
                  'BIN_MM',round(_bin152,4),'OTHER_ENV_MM',round(_other152,4),
                  'SLIP_MM',round(_slip152,3),'ROT_DEG',round(_rot152,3),flush=True)
        _reason152 = None
        if _bin152 > .1: _reason152 = 'BIN_PEN_GT_0_1MM'
        elif _other152 > .1: _reason152 = 'OTHER_ENV_PEN_GT_0_1MM'
        elif _bottom152 < 128.: _reason152 = 'OBJECT_BOTTOM_LT_128MM'
        elif _b152_loss >= 2: _reason152 = 'BOTH_LOST_2_FRAMES'
        elif _slip152 > 5.: _reason152 = 'SLIP_GT_5MM'
        elif _rot152 > 10.: _reason152 = 'REL_ROT_GT_10DEG'
        if _reason152 is not None:
            print('B152_GUARD_STOP',step+1,_reason152,flush=True)
            break
'''
assert 'from scipy.spatial.transform import Rotation' in source
source = source.replace(record_anchor,record_anchor+post,1)
source = source.replace('B407_43_3_5_149','B407_43_3_5_152',1)
source = source.replace('b407_149_ORIGINAL.json','b407_152_X12.json',1)
ast.parse(source)
PYFILE = OUT/'b407_152_X12.py'
RESULT = OUT/'b407_152_X12.json'
LOG = OUT/'b407_152_X12.log'
if PYFILE.exists():
    assert PYFILE.read_text()==source, 'GENERATED_SCRIPT_DIFFERS'
else:
    PYFILE.write_text(source)
print('========== B407.152 SETUP ==========',flush=True)
print('SOURCE: B407.149 ORIGINAL; first 559 frames unchanged',flush=True)
print('DX_MM: 12.0; NEW_FRAMES: 560..639',flush=True)
print('TARGET_BIN_CONFIRMED: NO',flush=True)
print('STATIC_PREFLIGHT: PASS; DYNAMIC: STARTING',flush=True)
assert not RESULT.exists(), f'EXISTING_RESULT_NOT_OVERWRITTEN: {RESULT}'
env=dict(os.environ); env['B386_EXPECTED_HASH']=sha
with LOG.open('w') as f:
    cp=subprocess.run([sys.executable,'-u',str(PYFILE)],env=env,stdout=f,stderr=subprocess.STDOUT)
print('SIMULATION_EXIT:',cp.returncode,flush=True)
print('LOG_TAIL:')
print('\n'.join(LOG.read_text().splitlines()[-32:]),flush=True)
if cp.returncode: raise SystemExit(cp.returncode)
assert RESULT.is_file(), 'RESULT_NOT_WRITTEN'
r=json.loads(RESULT.read_text()); rows=r['records']
assert r['scene_hash']==sha
assert 559 <= len(rows) <= 639
for k in (220,359,459,559):
    previous=base['records'][k-1]; current=rows[k-1]
    assert np.allclose(previous['actual_deg'],current['actual_deg'],atol=1e-5),f'BASELINE_CHANGED:{k}'
    assert np.allclose(previous['object_xyz'],current['object_xyz'],atol=1e-7),f'OBJECT_CHANGED:{k}'

# Reconstruct accurate endpoint AABB and BIN1 inner clearances from actual recorded simulation state.
from scipy.spatial.transform import Rotation
D=mujoco.MjData(m)
jnames=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
jids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in jnames]
qids=np.asarray([m.jnt_qposadr[j] for j in jids])
objid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom')
body=int(m.geom_bodyid[objid]); fj=int(m.body_jntadr[body]); oq=int(m.jnt_qposadr[fj])
assert int(m.jnt_type[fj])==int(mujoco.mjtJoint.mjJNT_FREE)
fixedid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'fixed_jaw_sph_tip3')
limits=geo['bin1_inner_bounds']; xmin,xmax,ymin,ymax=(float(limits[x]) for x in ('xmin','xmax','ymin','ymax'))
def state(row):
    D.qpos[:]=m.qpos0
    D.qpos[qids]=np.deg2rad(np.asarray(row['actual_deg'],float))
    D.qpos[oq:oq+3]=row['object_xyz']; D.qpos[oq+3:oq+7]=row['object_quaternion']
    D.qvel[:]=0; mujoco.mj_forward(m,D)
    op=D.geom_xpos[objid].copy(); R=D.geom_xmat[objid].reshape(3,3).copy()
    pp=D.geom_xpos[fixedid].copy(); F=D.geom_xmat[fixedid].reshape(3,3).copy()
    half=np.abs(R)@m.geom_size[objid,:3]
    mn,mx=op-half,op+half
    return {'object_xyz':op.tolist(),'bottom_mm':float(mn[2]*1000.),
            'clearances_mm':{'left':float((mn[0]-xmin)*1000.),'right':float((xmax-mx[0])*1000.),
                              'near':float((mn[1]-ymin)*1000.),'far':float((ymax-mx[1])*1000.)},
            'local_pos':F.T@(op-pp),'local_rot':F.T@R}
start=state(rows[558]); stop=state(rows[-1]); length=len(rows)-559
slipmax=rotmax=wallmax=othermax=0.
minbottom=float('inf'); both=0
for row in rows[559:]:
    x=state(row); minbottom=min(minbottom,x['bottom_mm'])
    slipmax=max(slipmax,float(np.linalg.norm(x['local_pos']-start['local_pos'])*1000.))
    rotmax=max(rotmax,float(np.degrees(Rotation.from_matrix(start['local_rot'].T@x['local_rot']).magnitude())))
    both+=bool(row['fixed_pad_contact'] and row['moving_pad_contact'])
    for c in row.get('all_contact_pairs',[]):
        a,b=str(c.get('geom1','')),str(c.get('geom2',''))
        pen=max(0.,-float(c.get('distance_mm',0)))
        if a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin'):
            wallmax=max(wallmax,pen)
        elif 'b386_object_geom' not in (a,b): othermax=max(othermax,pen)
summary={'stage':'B407.152','scene_hash':sha,'frames':len(rows),'alignment_frames':length,
         'early_stop':len(rows)<639,'object_xyz_last':stop['object_xyz'],
         'end_clearances_mm':stop['clearances_mm'],
         'xy_inside_bin1':all(v>=0 for v in stop['clearances_mm'].values()),
         'both_frames':both,'min_object_bottom_mm':minbottom if length else None,
         'max_bin_pen_mm':wallmax,'max_other_env_pen_mm':othermax,
         'max_local_slip_mm':slipmax,'max_local_rot_deg':rotmax,
         'release_verified':False,'full_transport_certified':False,
         'target_bin_confirmed':False,'real_robot_connection':False,'torque_enable':False,'active_scale':0.0}
OUTFILE=OUT/'b407_152_summary.json';OUTFILE.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('========== B407.152 FINAL ==========',flush=True)
for k,v in summary.items(): print(k.upper()+':',v,flush=True)
print('RESULT_JSON:',OUTFILE,flush=True)
print('B407.152 COMPLETE',flush=True)
