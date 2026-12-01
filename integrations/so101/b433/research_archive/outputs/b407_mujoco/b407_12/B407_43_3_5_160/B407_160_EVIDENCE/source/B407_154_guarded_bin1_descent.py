#!/usr/bin/env python3
"""B407.154: append guarded MuJoCo descent to the unmodified 639-frame B407.152 baseline.
Reuses validated B407.153 sampled joint goals, collision geometry; no hardware interaction.
This stage does NOT release the object or certify task success.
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
from scipy.spatial.transform import Rotation

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'unset HARDWARE_APPROVED'
ROOT = Path('outputs/b407_mujoco/b407_12')
OUT = ROOT/'B407_43_3_5_154'
OUT.mkdir(parents=True, exist_ok=True)
SRC=ROOT/'B407_43_3_5_152/b407_152_X12.py'
REF=ROOT/'B407_43_3_5_152/b407_152_X12.json'
SUM=ROOT/'B407_43_3_5_152/b407_152_summary.json'
PRE=ROOT/'B407_43_3_5_153/b407_153_bin1_descent_preflight.json'
GEO=ROOT/'B407_43_3_5_150/b407_150_bin1_placement_preflight.json'
for p in (SRC,REF,SUM,PRE,GEO): assert p.is_file(),f'MISSING: {p}'
ref=json.loads(REF.read_text()); summary=json.loads(SUM.read_text())
pre=json.loads(PRE.read_text()); geo=json.loads(GEO.read_text())
sha=ref['scene_hash']; assert sha==summary['scene_hash']==pre['scene_hash']==geo['scene_hash']
assert len(ref['records'])==639 and not summary['early_stop']
assert summary['xy_inside_bin1'] and summary['both_frames']==80
assert len(pre['results'])==7 and all(x['endpoint_pass'] and x['sampled_transition_pass'] for x in pre['results'])
assert [float(x['dz_mm']) for x in pre['results']]==[0.,-20.,-40.,-60.,-80.,-100.,-120.]
scene=Path(ref['scene']).expanduser(); assert scene.is_file()
assert hashlib.sha256(scene.read_bytes()).hexdigest()==sha
m=mujoco.MjModel.from_xml_path(str(scene.resolve()))
joint_names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
waypoints=[]
for item in pre['results']:
    q=np.asarray(item['q5_rad'],float); assert q.shape==(5,) and np.isfinite(q).all()
    for j,name in enumerate(joint_names):
        jid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name)
        assert jid>=0 and m.jnt_limited[jid]
        low,high=m.jnt_range[jid]; assert np.degrees(max(low-q[j],q[j]-high,0.))<.01
        q[j]=np.clip(q[j],low,high)
    waypoints.append(q)
# 6 x 40 frames, total 879 frames from the very same deterministic 639-frame replay.
N=40; EXTRA=6*N; EXPECTED=639+EXTRA
source=SRC.read_text()
loop='for step, action in enumerate(actions):'
ctrl_anchor='    d.ctrl[aids] = ctrl'
record_anchor='        "object_quaternion": object_quaternion.tolist(),\n\n    })'
append_anchor='actions = np.concatenate((actions, np.repeat(actions[-1:], 80, axis=0)), axis=0)'
for anchor in (loop,ctrl_anchor,record_anchor,append_anchor):
    assert source.count(anchor)==1,('SOURCE_LAYOUT_CHANGED',anchor,source.count(anchor))
# Prevent the old transport / alignment guards from erroneously treating planned descent as a drop.
assert source.count('if step >= 359:')==2,'B149_GUARD_LAYOUT_CHANGED'
assert source.count('if step >= 559:')==2,'B152_GUARD_LAYOUT_CHANGED'
source=source.replace('if step >= 359:','if 359 <= step < 559:')
source=source.replace('if step >= 559:','if 559 <= step < 639:')
source=source.replace(append_anchor,append_anchor+'''\n# B407.154: append 6 gradual 40-frame descent stages from B407.153 preflight.
actions = np.concatenate((actions, np.repeat(actions[-1:], 240, axis=0)), axis=0)''',1)
patch='''    # B407.154: descent follows the independently preflighted joint-space waypoints.
    if step == 639:
        _b154_qs=[d.qpos[qids[:5]].copy()]+[np.asarray(q,dtype=float) for q in __B154_GOALS__]
        _b154_pad=d.geom_xpos[fixed_pad_gid].copy()
        _b154_Rpad=d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _b154_obj=d.geom_xpos[object_gid].copy()
        _b154_Robj=d.geom_xmat[object_gid].reshape(3,3).copy()
        _b154_local_ref=_b154_Rpad.T@(_b154_obj-_b154_pad)
        _b154_localrot_ref=_b154_Rpad.T@_b154_Robj
        _b154_loss=0
        _b154_stop_reason=None
        print('B154_START_Q_DEG',np.rad2deg(_b154_qs[0]).round(4).tolist(),flush=True)
    if 639 <= step < 879:
        _seg154=min((step-639)//40,5)
        _u154=float(((step-639)%40+1)/40)
        _w154=_u154**3*(10.-15.*_u154+6.*_u154*_u154)
        ctrl[:5]=(1.-_w154)*_b154_qs[_seg154]+_w154*_b154_qs[_seg154+1]
        ctrl[5]=_b407139_hold[5]
    assert np.isfinite(ctrl).all()
'''.replace('__B154_GOALS__',repr([q.tolist() for q in waypoints[1:]]))
source=source.replace(ctrl_anchor,patch+ctrl_anchor,1)
# Apply strict guard to measured, post-step state. Floor contact is NOT treated as free success:
# stop on notable floor penetration; object must remain above the modeled floor throughout.
bounds=geo['bin1_inner_bounds']
post='''
    if step >= 639:
        _p154=d.geom_xpos[fixed_pad_gid].copy()
        _r154=d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _o154=d.geom_xpos[object_gid].copy()
        _O154=d.geom_xmat[object_gid].reshape(3,3).copy()
        _local154=_r154.T@(_o154-_p154)
        _localR154=_r154.T@_O154
        _slip154=float(np.linalg.norm(_local154-_b154_local_ref)*1000.)
        _rot154=float(np.degrees(Rotation.from_matrix(_b154_localrot_ref.T@_localR154).magnitude()))
        _half154=np.abs(_O154)@m.geom_size[object_gid,:3]
        _min154=_o154-_half154; _max154=_o154+_half154
        _bottom154=float(_min154[2]*1000.)
        _clear154=[(_min154[0]-__XMIN__)*1000.,(__XMAX__-_max154[0])*1000.,
                  (_min154[1]-__YMIN__)*1000.,(__YMAX__-_max154[1])*1000.]
        _bin154=_env154=_floor154=_nonpad154=0.
        for _c154 in contact_pairs:
            _a154,_b154=str(_c154.get('geom1','')),str(_c154.get('geom2',''))
            _pen154=max(0.,-float(_c154.get('distance_mm',0.)))
            _obj154='b386_object_geom' in (_a154,_b154)
            _other154=_b154 if _a154=='b386_object_geom' else _a154
            _pads154=('fixed_jaw_sph_tip3','moving_jaw_sph_tip3')
            if _obj154 and _other154=='b386_visual_bin1_floor':
                _floor154=max(_floor154,_pen154)
            elif _a154.startswith('b386_visual_bin') or _b154.startswith('b386_visual_bin'):
                _bin154=max(_bin154,_pen154)
            elif _obj154 and _other154 not in _pads154:
                _nonpad154=max(_nonpad154,_pen154)
            elif not _obj154:
                _env154=max(_env154,_pen154)
        _b154_loss=0 if (fixed_hit and moving_hit) else _b154_loss+1
        if (step+1)%10==0 or step==639:
            print('B154_PROGRESS',step+1,'Z_MM',round(float(_o154[2]*1000),2),
                  'BOTTOM_MM',round(_bottom154,3),
                  'MIN_XY_CLEAR_MM',round(float(min(_clear154)),3),
                  'BOTH',bool(fixed_hit and moving_hit),
                  'BIN_MM',round(_bin154,4),'FLOOR_MM',round(_floor154,4),
                  'ENV_MM',round(_env154,4),'NONPAD_MM',round(_nonpad154,4),
                  'SLIP_MM',round(_slip154,3),'ROT_DEG',round(_rot154,3),flush=True)
        _stop154=None
        if _bin154>.1: _stop154='BIN_PEN_GT_0_1MM'
        elif _floor154>.1: _stop154='FLOOR_PEN_GT_0_1MM'
        elif _env154>.1: _stop154='OTHER_ENV_PEN_GT_0_1MM'
        elif _nonpad154>.1: _stop154='OBJECT_NONPAD_PEN_GT_0_1MM'
        elif min(_clear154)<0: _stop154='OBJECT_OUTSIDE_BIN1_XY'
        elif _bottom154<0: _stop154='OBJECT_BELOW_WORLD_Z_ZERO'
        elif _b154_loss>=2: _stop154='BOTH_LOST_2_FRAMES'
        elif _slip154>5.: _stop154='LOCAL_SLIP_GT_5MM'
        elif _rot154>10.: _stop154='LOCAL_ROT_GT_10DEG'
        if _stop154:
            _b154_stop_reason=_stop154
            print('B154_GUARD_STOP',step+1,_stop154,flush=True)
            break
'''
for k,v in {'__XMIN__':bounds['xmin'],'__XMAX__':bounds['xmax'],'__YMIN__':bounds['ymin'],'__YMAX__':bounds['ymax']}.items():
    post=post.replace(k,repr(float(v)))
source=source.replace(record_anchor,record_anchor+post,1)
assert source.count('B407_43_3_5_152')==1
assert source.count('b407_152_X12.json')==1
source=source.replace('B407_43_3_5_152','B407_43_3_5_154',1)
source=source.replace('b407_152_X12.json','b407_154_DESCENT.json',1)
ast.parse(source)
script=OUT/'b407_154_DESCENT.py'; result=OUT/'b407_154_DESCENT.json'; log=OUT/'b407_154_DESCENT.log'
if script.exists(): assert script.read_text()==source,'GENERATED_SCRIPT_DIFFERS'
else: script.write_text(source)
assert not result.exists(),f'EXISTING_RESULT_DO_NOT_OVERWRITE: {result}'
print('========== B407.154 SETUP ==========',flush=True)
print('SOURCE: B407.152 deterministic 639-frame replay, unchanged controls',flush=True)
print('DESCENT: 6 x 40 frames, -120mm; no release',flush=True)
print('STATIC_PREFLIGHT: B407.153 7/7 PASS',flush=True)
print('SCENE_HASH:',sha,flush=True)
env=dict(os.environ); env['B386_EXPECTED_HASH']=sha
with log.open('w') as f:
    cp=subprocess.run([sys.executable,'-u',str(script)],env=env,stdout=f,stderr=subprocess.STDOUT)
print('SIMULATION_EXIT:',cp.returncode,flush=True)
print('LOG_TAIL:\n'+'\n'.join(log.read_text().splitlines()[-35:]),flush=True)
if cp.returncode: raise SystemExit(cp.returncode)
assert result.exists(),'DYNAMIC_RESULT_MISSING'
run=json.loads(result.read_text()); rows=run['records']
assert run['scene_hash']==sha and 639<=len(rows)<=EXPECTED
for frame in (70,220,359,459,559,600,639):
    a,b=ref['records'][frame-1],rows[frame-1]
    assert np.allclose(a['actual_deg'],b['actual_deg'],atol=1e-5),f'BASELINE_JOINT_CHANGED:{frame}'
    assert np.allclose(a['object_xyz'],b['object_xyz'],atol=1e-7),f'BASELINE_OBJECT_CHANGED:{frame}'
D=mujoco.MjData(m)
jnames=joint_names+['gripper']; jids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in jnames]
qids=np.array([m.jnt_qposadr[j] for j in jids])
obj=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom')
fix=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'fixed_jaw_sph_tip3')
body=int(m.geom_bodyid[obj]); free=int(m.body_jntadr[body]); oq=int(m.jnt_qposadr[free])
assert int(m.jnt_type[free])==int(mujoco.mjtJoint.mjJNT_FREE)
xmin,xmax,ymin,ymax=(float(bounds[k]) for k in ('xmin','xmax','ymin','ymax'))
def state(row):
    D.qpos[:]=m.qpos0; D.qpos[qids]=np.deg2rad(row['actual_deg'])
    D.qpos[oq:oq+3]=row['object_xyz'];D.qpos[oq+3:oq+7]=row['object_quaternion']
    D.qvel[:]=0;mujoco.mj_forward(m,D)
    op=D.geom_xpos[obj].copy(); R=D.geom_xmat[obj].reshape(3,3).copy()
    pp=D.geom_xpos[fix].copy(); P=D.geom_xmat[fix].reshape(3,3).copy()
    half=np.abs(R)@m.geom_size[obj,:3];mn,mx=op-half,op+half
    return {'object_xyz':op.tolist(),'bottom_mm':float(mn[2]*1000),
            'xy_clear_mm':[float((mn[0]-xmin)*1000),float((xmax-mx[0])*1000),
                           float((mn[1]-ymin)*1000),float((ymax-mx[1])*1000)],
            'local_pos':P.T@(op-pp),'local_rot':P.T@R}
start=state(rows[638]); last=state(rows[-1]); descent=rows[639:]
mins=float('inf'); maxwall=maxfloor=maxenv=maxnonpad=0.; maxslip=maxrot=0.; both=0; minclear=float('inf')
for row in descent:
    x=state(row);mins=min(mins,x['bottom_mm']); minclear=min(minclear,*x['xy_clear_mm'])
    maxslip=max(maxslip,float(np.linalg.norm(x['local_pos']-start['local_pos'])*1000))
    maxrot=max(maxrot,float(np.degrees(Rotation.from_matrix(start['local_rot'].T@x['local_rot']).magnitude())))
    both+=bool(row['fixed_pad_contact'] and row['moving_pad_contact'])
    for c in row.get('all_contact_pairs',[]):
        a,b=str(c.get('geom1','')),str(c.get('geom2',''))
        pen=max(0.,-float(c.get('distance_mm',0)))
        if 'b386_object_geom' in (a,b) and (b if a=='b386_object_geom' else a)=='b386_visual_bin1_floor':
            maxfloor=max(maxfloor,pen)
        elif a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin'):
            maxwall=max(maxwall,pen)
        elif 'b386_object_geom' in (a,b) and (b if a=='b386_object_geom' else a) not in ('fixed_jaw_sph_tip3','moving_jaw_sph_tip3'):
            maxnonpad=max(maxnonpad,pen)
        elif 'b386_object_geom' not in (a,b):
            maxenv=max(maxenv,pen)
result_summary={'stage':'B407.154','scene_hash':sha,'frames':len(rows),'descent_frames':len(descent),
                'early_stop':len(rows)<EXPECTED,'last_object_xyz':last['object_xyz'],
                'last_bottom_mm':last['bottom_mm'],'min_bottom_mm':mins if descent else None,
                'min_xy_inner_clearance_mm':minclear if descent else None,
                'both_pad_frames':both,'max_bin_wall_pen_mm':maxwall,'max_bin1_floor_pen_mm':maxfloor,
                'max_other_environment_pen_mm':maxenv,'max_object_nonpad_pen_mm':maxnonpad,
                'max_local_slip_mm':maxslip,'max_local_rot_deg':maxrot,
                'release_verified':False,'placement_verified':False,'target_bin_confirmed':False,
                'full_task_success_certified':False,'real_robot_connection':False,'torque_enable':False,
                'active_scale':0.0}
dst=OUT/'b407_154_summary.json';dst.write_text(json.dumps(result_summary,indent=2,ensure_ascii=False))
print('========== B407.154 FINAL ==========',flush=True)
for k,v in result_summary.items():print(k.upper()+':',v,flush=True)
print('RESULT_JSON:',dst,flush=True)
print('B407.154 COMPLETE',flush=True)
