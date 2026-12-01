#!/usr/bin/env python3
"""B407.156: MuJoCo-only guarded release from deterministic B407.155 frame879.
No source scene changes, no real robot interface, and no task-success claim.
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

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must remain 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'unset HARDWARE_APPROVED'
ROOT = Path('outputs/b407_mujoco/b407_12')
OUT = ROOT/'B407_43_3_5_156'
OUT.mkdir(parents=True, exist_ok=True)
SRC = ROOT/'B407_43_3_5_155/b407_155_DESCENT.py'
REF = ROOT/'B407_43_3_5_155/b407_155_DESCENT.json'
SUM = ROOT/'B407_43_3_5_155/b407_155_summary.json'
GEO = ROOT/'B407_43_3_5_150/b407_150_bin1_placement_preflight.json'
for p in (SRC, REF, SUM, GEO):
    assert p.is_file(), f'MISSING: {p}'
ref=json.loads(REF.read_text()); summ=json.loads(SUM.read_text());geo=json.loads(GEO.read_text())
sha=ref['scene_hash']
assert sha==summ['scene_hash']==geo['scene_hash']
assert len(ref['records'])==879 and summ['frames']==879 and not summ['early_stop']
assert summ['both_pad_frames_descent']==240 and summ['max_new_or_growth_nonpad_mm']<=.1
scene=Path(ref['scene']).expanduser()
assert scene.is_file() and hashlib.sha256(scene.read_bytes()).hexdigest()==sha
m=mujoco.MjModel.from_xml_path(str(scene.resolve()))
row=ref['records'][-1]
assert row['fixed_pad_contact'] and row['moving_pad_contact']

jnames=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
jids=[int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)) for n in jnames]
assert min(jids)>=0 and m.jnt_limited[jids[5]]
qids=np.asarray([m.jnt_qposadr[j] for j in jids],dtype=int)
objid=int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom'))
fixid=int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'fixed_jaw_sph_tip3'))
movid=int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'moving_jaw_sph_tip3'))
assert min(objid,fixid,movid)>=0
body=int(m.geom_bodyid[objid]); free=int(m.body_jntadr[body]); assert int(m.jnt_type[free])==int(mujoco.mjtJoint.mjJNT_FREE)
oqid=int(m.jnt_qposadr[free])
startq=np.deg2rad(np.asarray(row['actual_deg'],float)); assert startq.shape==(6,)
qlow,qhigh=map(float,m.jnt_range[jids[5]])
D=mujoco.MjData(m)

def gap(q):
    D.qpos[:]=m.qpos0
    D.qpos[qids]=startq
    D.qpos[qids[5]]=q
    D.qpos[oqid:oqid+3]=np.asarray(row['object_xyz'],float)
    D.qpos[oqid+3:oqid+7]=np.asarray(row['object_quaternion'],float)
    D.qvel[:]=0
    mujoco.mj_forward(m,D)
    return float(np.linalg.norm(D.geom_xpos[fixid]-D.geom_xpos[movid])*1000)

candidates=[(qlow,gap(qlow)),(qhigh,gap(qhigh))]
opening,open_gap=max(candidates,key=lambda x:x[1]); holdgap=gap(startq[5]);
assert open_gap > holdgap + 2.0, ('NO_CONFIRMED_OPENING_GAP',candidates,holdgap)
assert qlow <= opening <= qhigh
print('========== B407.156 OPENING GEOMETRY ==========',flush=True)
print('SCENE_HASH: PASS',flush=True)
print('GRIPPER_LIMIT_RAD:',[qlow,qhigh],flush=True)
print('ENDPOINT_GAPS_MM:',candidates,flush=True)
print('START_GRIPPER_RAD:',float(startq[5]),'START_GAP_MM:',holdgap,flush=True)
print('OPEN_GRIPPER_RAD:',opening,'OPEN_GAP_MM:',open_gap,flush=True)

source=SRC.read_text()
loop='for step, action in enumerate(actions):'
ctrl='    d.ctrl[aids] = ctrl'
record='        "object_quaternion": object_quaternion.tolist(),\n\n    })'
for anchor in (loop,ctrl,record):
    assert source.count(anchor)==1,('SOURCE_LAYOUT_MISMATCH',anchor,source.count(anchor))
# Previously installed descent checks only apply during frames640-879.
# The expected loss of two-pad contact after release must not trigger descent guards.
assert source.count('if step >= 639:')==1,'DESCENT_GUARD_LAYOUT_CHANGED'
source=source.replace('if step >= 639:', 'if 639 <= step < 879:', 1)
assert source.count('if 639 <= step < 879:')>=2
# Append 60 frames slowly opening, followed by 160 frames holding open and settling.
source=source.replace(loop,'''# B407.156: release only after the original 879 verified frames.
actions=np.concatenate((actions,np.repeat(actions[-1:],220,axis=0)),axis=0)
'''+loop,1)
patch='''    if step == 879:
        _b156_arm=d.qpos[qids[:5]].copy()
        _b156_hold_grip=float(d.qpos[qids[5]])
        _b156_open=float(__OPENING__)
        _b156_start_pos=d.geom_xpos[object_gid].copy()
        print('B156_RELEASE_START',880,'GRIP_RAD',_b156_hold_grip,'OPEN_TARGET',_b156_open,flush=True)
    if step >= 879:
        ctrl[:5]=_b156_arm
        _t156=step-879
        _u156=float(np.clip((_t156+1)/60.,0.,1.))
        _smooth156=_u156**3*(10.-15.*_u156+6.*_u156*_u156)
        ctrl[5]=(1.-_smooth156)*_b156_hold_grip+_smooth156*_b156_open
    assert np.isfinite(ctrl).all()
'''.replace('__OPENING__',repr(float(opening)))
source=source.replace(ctrl,patch+ctrl,1)
bounds=geo['bin1_inner_bounds']
for key in ('xmin','xmax','ymin','ymax'): assert key in bounds
post='''
    if step >= 879:
        _R156=d.geom_xmat[object_gid].reshape(3,3).copy()
        _p156=d.geom_xpos[object_gid].copy()
        _half156=np.abs(_R156)@m.geom_size[object_gid,:3]
        _mn156,_mx156=_p156-_half156,_p156+_half156
        _clear156=[(_mn156[0]-__XMIN__)*1000.,(__XMAX__-_mx156[0])*1000.,
                   (_mn156[1]-__YMIN__)*1000.,(__YMAX__-_mx156[1])*1000.]
        _wall156=_floor156=_env156=0.
        _support156=False
        for _c156 in contact_pairs:
            _a156,_b156=str(_c156.get('geom1','')),str(_c156.get('geom2',''))
            _other156=_b156 if _a156=='b386_object_geom' else _a156
            _obj156='b386_object_geom' in (_a156,_b156)
            _pen156=max(0.,-float(_c156.get('distance_mm',0.)))
            if _obj156 and _other156=='b386_visual_bin1_floor':
                _floor156=max(_floor156,_pen156)
                _support156=True
            elif _a156.startswith('b386_visual_bin') or _b156.startswith('b386_visual_bin'):
                _wall156=max(_wall156,_pen156)
            elif not _obj156:
                _env156=max(_env156,_pen156)
        if not hasattr(d,'_b156_dummy'):
            pass
        if (step+1)%20==0 or step==879:
            print('B156_PROGRESS','FRAME',step+1,'OBJECT_XYZ',_p156.round(6).tolist(),
                  'BOTTOM_MM',round(float(_mn156[2]*1000.),3),
                  'MIN_XY_CLEAR_MM',round(float(min(_clear156)),3),
                  'BOTH_PADS',bool(fixed_hit and moving_hit),
                  'FLOOR_CONTACT',_support156,'FLOOR_PEN_MM',round(_floor156,4),
                  'WALL_PEN_MM',round(_wall156,4),'OTHER_ENV_MM',round(_env156,4),flush=True)
        _reason156=None
        if not np.isfinite(_p156).all(): _reason156='NONFINITE_OBJECT_POSITION'
        elif min(_clear156)<-0.1: _reason156='OBJECT_OUTSIDE_BIN1_XY'
        elif _wall156>.1: _reason156='BIN_WALL_PEN_GT_0_1MM'
        elif _env156>.1: _reason156='OTHER_ENV_PEN_GT_0_1MM'
        elif _floor156>1.: _reason156='BIN1_FLOOR_PEN_GT_1MM'
        elif _mn156[2]<-.002: _reason156='OBJECT_BELOW_WORLD_Z_MINUS_2MM'
        if _reason156:
            print('B156_GUARD_STOP',step+1,_reason156,flush=True)
            break
'''
for k,v in {'__XMIN__':bounds['xmin'],'__XMAX__':bounds['xmax'],
            '__YMIN__':bounds['ymin'],'__YMAX__':bounds['ymax']}.items():
    post=post.replace(k,repr(float(v)))
post=post.replace("        if not hasattr(d,'_b156_dummy'):\n            pass\n",'')
source=source.replace(record,record+post,1)
assert source.count('B407_43_3_5_155')==1
assert source.count('b407_155_DESCENT.json')==1
source=source.replace('B407_43_3_5_155','B407_43_3_5_156',1)
source=source.replace('b407_155_DESCENT.json','b407_156_RELEASE.json',1)
ast.parse(source)
script=OUT/'b407_156_RELEASE.py'; result=OUT/'b407_156_RELEASE.json'; log=OUT/'b407_156_RELEASE.log'
if script.exists(): assert script.read_text()==source,'GENERATED_SCRIPT_DIFFERS'
else: script.write_text(source)
assert not result.exists(),f'EXISTING_RESULT_DO_NOT_OVERWRITE:{result}'
print('========== B407.156 GUARDED RELEASE DYNAMICS ==========',flush=True)
print('BASELINE: FIRST_879_FRAMES_UNCHANGED',flush=True)
print('RELEASE: 60_FRAME_SMOOTH_OPEN + 160_FRAME_SETTLE; ARM_HOLD',flush=True)
print('TARGET_BIN_CONFIRMED: NO',flush=True)
env=dict(os.environ);env['B386_EXPECTED_HASH']=sha
with log.open('w') as f:
    cp=subprocess.run([sys.executable,'-u',str(script)],env=env,stdout=f,stderr=subprocess.STDOUT)
print('SIMULATION_EXIT:',cp.returncode,flush=True)
print('LOG_TAIL:\n'+'\n'.join(log.read_text().splitlines()[-35:]),flush=True)
if cp.returncode: raise SystemExit(cp.returncode)
assert result.is_file(),'RELEASE_RESULT_MISSING'
run=json.loads(result.read_text());rows=run['records']
assert run['scene_hash']==sha and 879 <= len(rows) <= 1099
for frame in (70,220,359,559,639,700,800,879):
    a,b=ref['records'][frame-1],rows[frame-1]
    assert np.allclose(a['actual_deg'],b['actual_deg'],atol=1e-5),f'BASELINE_CHANGED_FRAME{frame}'
    assert np.allclose(a['object_xyz'],b['object_xyz'],atol=1e-7),f'OBJECT_CHANGED_FRAME{frame}'

floor_gid=int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'b386_visual_bin1_floor'))
assert floor_gid>=0
D2=mujoco.MjData(m)
D2.qpos[:]=m.qpos0
mujoco.mj_forward(m,D2)
floor_top=float(D2.geom_xpos[floor_gid,2] + (np.abs(D2.geom_xmat[floor_gid].reshape(3,3))@m.geom_size[floor_gid,:3])[2])

def frame_metrics(row):
    D2.qpos[:]=m.qpos0
    D2.qpos[qids]=np.deg2rad(np.asarray(row['actual_deg'],float))
    D2.qpos[oqid:oqid+3]=row['object_xyz']
    D2.qpos[oqid+3:oqid+7]=row['object_quaternion']
    D2.qvel[:]=0
    mujoco.mj_forward(m,D2)
    p=D2.geom_xpos[objid].copy()
    R=D2.geom_xmat[objid].reshape(3,3)
    half=np.abs(R)@m.geom_size[objid,:3]
    mn,mx=p-half,p+half
    return {'pos':p,'bottom_mm':float(mn[2]*1000),
            'floor_gap_mm':float((mn[2]-floor_top)*1000),
            'xy_clear_mm':[(mn[0]-bounds['xmin'])*1000,(bounds['xmax']-mx[0])*1000,
                           (mn[1]-bounds['ymin'])*1000,(bounds['ymax']-mx[1])*1000]}

new=rows[879:];last=frame_metrics(rows[-1]);first=frame_metrics(rows[878]);
metrics=[frame_metrics(x) for x in new]
maxwall=maxfloor=maxenv=0.;floor_contact=0;both=0
for r in new:
    both+=int(bool(r['fixed_pad_contact'] and r['moving_pad_contact']))
    for c in r.get('all_contact_pairs',[]):
        a,b=str(c.get('geom1','')),str(c.get('geom2',''))
        pen=max(0.,-float(c.get('distance_mm',0.)))
        obj='b386_object_geom' in (a,b)
        other=b if a=='b386_object_geom' else a
        if obj and other=='b386_visual_bin1_floor':
            floor_contact+=1;maxfloor=max(maxfloor,pen)
        elif a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin'):
            maxwall=max(maxwall,pen)
        elif not obj:
            maxenv=max(maxenv,pen)
last30=metrics[-30:]
settle_span_mm=float(np.ptp(np.stack([x['pos'] for x in last30]),axis=0).max()*1000) if len(last30)==30 else None
last30_pads=sum(int(r['fixed_pad_contact'] or r['moving_pad_contact']) for r in new[-30:])
summary={'stage':'B407.156','scene_hash':sha,'frames':len(rows),'release_frames':len(new),
         'early_stop':len(rows)<1099,'start_object_xyz':first['pos'].tolist(),
         'last_object_xyz':last['pos'].tolist(),'last_bottom_mm':last['bottom_mm'],
         'bin1_floor_top_mm':floor_top*1000,'last_bottom_to_bin1_floor_mm':last['floor_gap_mm'],
         'end_min_xy_inner_clearance_mm':float(min(last['xy_clear_mm'])),
         'all_release_frames_xy_inside':all(min(x['xy_clear_mm'])>=-.1 for x in metrics),
         'both_pad_frames_during_release':both,'last30_frames_any_pad_contact':last30_pads,
         'bin1_floor_contact_pairs_count':floor_contact,
         'max_bin1_floor_pen_mm':maxfloor,'max_bin_wall_pen_mm':maxwall,
         'max_other_env_pen_mm':maxenv,'last30_position_span_mm':settle_span_mm,
         'released_from_gripper_candidate':bool(last30_pads==0),
         'stable_placement_candidate':bool(len(rows)==1099 and last30_pads==0
                                           and settle_span_mm is not None and settle_span_mm<=2.
                                           and abs(last['floor_gap_mm'])<=3.
                                           and min(last['xy_clear_mm'])>=0 and maxwall<=.1),
         'target_bin_confirmed':False,'full_task_success_certified':False,
         'real_robot_connection':False,'torque_enable':False,'active_scale':0.0}
out=OUT/'b407_156_summary.json';out.write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print('========== B407.156 FINAL ==========',flush=True)
for k,v in summary.items(): print(k.upper()+':',v,flush=True)
print('RESULT_JSON:',out,flush=True)
print('B407.156 COMPLETE',flush=True)
