#!/usr/bin/env python3
"""B407.153 simulation-only: static incremental descent reachability from actual B407.152 frame639.
No physics stepping, no robot IO, no modification of original scene, controls, or collision masks.
"""
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must remain zero'
assert not os.environ.get('HARDWARE_APPROVED'), 'unset HARDWARE_APPROVED'
ROOT=Path('outputs/b407_mujoco/b407_12')
OUT=ROOT/'B407_43_3_5_153'
OUT.mkdir(parents=True,exist_ok=True)
P=ROOT/'B407_43_3_5_152/b407_152_X12.json'
S=ROOT/'B407_43_3_5_152/b407_152_summary.json'
G=ROOT/'B407_43_3_5_150/b407_150_bin1_placement_preflight.json'
for p in (P,S,G): assert p.is_file(),f'MISSING: {p}'
run=json.loads(P.read_text()); summ=json.loads(S.read_text()); geo=json.loads(G.read_text())
sha=run['scene_hash']; assert sha==summ['scene_hash']==geo['scene_hash']
assert len(run['records'])==639 and not summ['early_stop']
assert summ['xy_inside_bin1'] and summ['both_frames']==80
scene=Path(run['scene']).expanduser(); assert scene.is_file() and hashlib.sha256(scene.read_bytes()).hexdigest()==sha
m=mujoco.MjModel.from_xml_path(str(scene.resolve())); d=mujoco.MjData(m)
def oid(kind,name):
    i=int(mujoco.mj_name2id(m,kind,name)); assert i>=0,name; return i
J=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
jid=[oid(mujoco.mjtObj.mjOBJ_JOINT,n) for n in J]
qids=np.array([int(m.jnt_qposadr[j]) for j in jid])
fix=oid(mujoco.mjtObj.mjOBJ_GEOM,'fixed_jaw_sph_tip3')
mov=oid(mujoco.mjtObj.mjOBJ_GEOM,'moving_jaw_sph_tip3')
obj=oid(mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom')
assert int(m.geom_type[obj])==int(mujoco.mjtGeom.mjGEOM_BOX)
body=int(m.geom_bodyid[obj]); fj=int(m.body_jntadr[body]); assert int(m.jnt_type[fj])==int(mujoco.mjtJoint.mjJNT_FREE)
oq=int(m.jnt_qposadr[fj]); row=run['records'][-1]
assert row['fixed_pad_contact'] and row['moving_pad_contact']
q0=np.deg2rad(np.asarray(row['actual_deg'],float)); xyz0=np.asarray(row['object_xyz'],float); quat0=np.asarray(row['object_quaternion'],float)
assert q0.shape==(6,) and xyz0.shape==(3,) and quat0.shape==(4,)
lo=np.array([m.jnt_range[j,0] for j in jid[:5]],float); hi=np.array([m.jnt_range[j,1] for j in jid[:5]],float)
excess=np.rad2deg(np.abs(q0[:5]-np.clip(q0[:5],lo,hi)))
assert np.max(excess)<.01,('START_JOINT_EXCESS_DEG',np.max(excess))
q0[:5]=np.clip(q0[:5],lo,hi)

def forward(q,op,oq4):
    d.qpos[:]=m.qpos0; d.qpos[qids[:5]]=q; d.qpos[qids[5]]=q0[5]
    d.qpos[oq:oq+3]=op;d.qpos[oq+3:oq+7]=oq4;d.qvel[:]=0
    mujoco.mj_forward(m,d)

def gripper_pose():
    p=d.geom_xpos[fix].copy()
    rot=Rotation.from_matrix(d.geom_xmat[fix].reshape(3,3).copy())
    midpoint=(p+d.geom_xpos[mov].copy())/2
    return p,rot,midpoint

forward(q0[:5],xyz0,quat0)
p0,R0,mid0=gripper_pose()
q_xyzw=np.array([*quat0[1:4],quat0[0]])
object_rot0=Rotation.from_quat(q_xyzw)
local_pos=R0.inv().apply(xyz0-p0); local_rot=R0.inv()*object_rot0
bounds=geo['bin1_inner_bounds']; xmin,xmax,ymin,ymax=(float(bounds[k]) for k in ('xmin','xmax','ymin','ymax'))
assert xmin<xmax and ymin<ymax

def install(q):
    forward(q,xyz0,quat0)
    p,rot,mid=gripper_pose()
    op=p+rot.apply(local_pos)
    qr=(rot*local_rot).as_quat(); oq4=[qr[3],*qr[:3]]
    forward(q,op,oq4)
    return gripper_pose()[2],gripper_pose()[1]

def gname(i):
    return mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(i)) or f'geom_{i}'

def inspect(q):
    midpoint,rot=install(q)
    op=d.geom_xpos[obj].copy(); R=d.geom_xmat[obj].reshape(3,3).copy()
    half=np.abs(R)@m.geom_size[obj,:3]
    mn,mx=op-half,op+half
    clear={'left':(mn[0]-xmin)*1000,'right':(xmax-mx[0])*1000,
           'near':(mn[1]-ymin)*1000,'far':(ymax-mx[1])*1000}
    wall=env=obj_floor=nonpad=0.; top=[]
    for k in range(d.ncon):
        c=d.contact[k]; pen=max(0.,-float(c.dist))*1000
        if pen<=1e-6: continue
        a,b=gname(c.geom1),gname(c.geom2)
        bin_hit=a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin')
        obj_hit='b386_object_geom' in (a,b)
        other=(b if a=='b386_object_geom' else a)
        target_pad=obj_hit and other in ('fixed_jaw_sph_tip3','moving_jaw_sph_tip3')
        # Object touching bin floor at destination is a planned contact, but not permitted to penetrate >0.1 mm.
        obj_bin_floor=obj_hit and other=='b386_visual_bin1_floor'
        if obj_bin_floor: obj_floor=max(obj_floor,pen)
        elif bin_hit: wall=max(wall,pen)
        elif obj_hit and not target_pad: nonpad=max(nonpad,pen)
        elif not obj_hit: env=max(env,pen)
        top.append({'pair':[a,b],'pen_mm':round(pen,5),'object_bin1_floor':obj_bin_floor})
    return {'object_xyz_m':op.tolist(),'bottom_mm':float(mn[2]*1000),
            'clearances_mm':{k:float(v) for k,v in clear.items()},
            'xy_inside':all(v>=0 for v in clear.values()),
            'wall_excluding_object_bin1_floor_mm':float(wall),
            'object_bin1_floor_pen_mm':float(obj_floor),
            'other_environment_mm':float(env),'nonpad_object_mm':float(nonpad),
            'orientation_delta_deg':float(np.degrees((R0.inv()*rot).magnitude())),
            'top_contacts':sorted(top,key=lambda e:-e['pen_mm'])[:8]}

start=inspect(q0[:5]); assert abs(start['bottom_mm']-float(summ['min_object_bottom_mm']))<5
rng=np.random.default_rng(153)
current=q0[:5].copy()
results=[]
print('========== B407.153 BIN1 DESCENT PREFLIGHT ==========',flush=True)
print('SCENE_HASH: PASS',flush=True)
print('SOURCE: B407.152 frame639; rigid object-pad pose approximation',flush=True)
print('START_OBJECT_BOTTOM_MM:',round(start['bottom_mm'],4),flush=True)
print('START_XY_CLEARANCES_MM:',{k:round(v,3) for k,v in start['clearances_mm'].items()},flush=True)
print('TARGET_BIN_CONFIRMED: NO',flush=True)
# Only preflight descent levels; no direct release or assumption of floor contact success.
for dz_mm in (0.,-20.,-40.,-60.,-80.,-100.,-120.):
    target=mid0+np.array([0.,0.,dz_mm/1000])
    choices=[]
    if dz_mm==0:
        seeds=[q0[:5].copy()]
    else:
        seeds=[current.copy(),q0[:5].copy(),np.clip(current+rng.normal(0,.06,5),lo,hi)]
    for weight in ((10.,) if dz_mm==0 else (8.,20.)):
        for seed in seeds:
            if dz_mm==0:
                q=q0[:5].copy()
            else:
                def residual(q):
                    forward(q,xyz0,quat0)
                    _,rot,mid=gripper_pose()
                    return np.r_[(mid-target)*1000,(R0.inv()*rot).as_rotvec()*weight,(q-current)*.25]
                fit=least_squares(residual,np.clip(seed,lo+1e-8,hi-1e-8),bounds=(lo+1e-9,hi-1e-9),max_nfev=140)
                q=np.clip(fit.x,lo,hi)
            mid,rot=install(q); info=inspect(q)
            pos_err=float(np.linalg.norm(mid-target)*1000)
            # Descent may change object pitch. The globally fixed 10-degree threshold is retained here.
            ok=(pos_err<=3 and info['orientation_delta_deg']<=10
                and info['wall_excluding_object_bin1_floor_mm']<=.1
                and info['object_bin1_floor_pen_mm']<=.1
                and info['other_environment_mm']<=.1 and info['xy_inside'])
            choices.append({'dz_mm':dz_mm,'q5_rad':q.tolist(),
                            'position_error_mm':round(pos_err,5),'endpoint_pass':bool(ok),**info})
    best=min(choices,key=lambda c:(not c['endpoint_pass'],
        c['position_error_mm']+.35*c['orientation_delta_deg']+10*(c['wall_excluding_object_bin1_floor_mm']+c['other_environment_mm']+c['object_bin1_floor_pen_mm'])
        +5*max(0.,-min(c['clearances_mm'].values()))))
    best['sampled_transition_checked']=False
    best['sampled_transition_pass']=False
    if best['endpoint_pass'] and dz_mm!=0:
        maxwall=maxenv=maxfloor=0.; minclear=1e5; maxorientation=0.
        for i in range(61):
            t=i/60; u=t**3*(10-15*t+6*t*t)
            state=inspect((1-u)*current+u*np.asarray(best['q5_rad']))
            maxwall=max(maxwall,state['wall_excluding_object_bin1_floor_mm'])
            maxenv=max(maxenv,state['other_environment_mm'])
            maxfloor=max(maxfloor,state['object_bin1_floor_pen_mm'])
            maxorientation=max(maxorientation,state['orientation_delta_deg'])
            minclear=min(minclear,*state['clearances_mm'].values())
        best.update({'sampled_transition_checked':True,
                     'path_max_wall_mm':maxwall,'path_max_environment_mm':maxenv,
                     'path_max_floor_pen_mm':maxfloor,'path_min_xy_clearance_mm':minclear,
                     'path_max_orientation_delta_deg':maxorientation,
                     'sampled_transition_pass':bool(maxwall<=.1 and maxenv<=.1 and maxfloor<=.1 and minclear>=0 and maxorientation<=10)})
        if best['sampled_transition_pass']: current=np.asarray(best['q5_rad'])
    elif dz_mm==0:
        best['sampled_transition_checked']=True
        best['sampled_transition_pass']=True
    results.append(best)
    print('DZ_MM:',dz_mm,'POS_ERR_MM:',best['position_error_mm'],
          'ORI_DEG:',round(best['orientation_delta_deg'],4),
          'BOTTOM_MM:',round(best['bottom_mm'],3),
          'MIN_XY_CLEAR_MM:',round(min(best['clearances_mm'].values()),3),
          'WALL_MM:',round(best['wall_excluding_object_bin1_floor_mm'],4),
          'FLOOR_PEN_MM:',round(best['object_bin1_floor_pen_mm'],4),
          'ENV_MM:',round(best['other_environment_mm'],4),
          'END_PASS:',best['endpoint_pass'],
          'SEG_PASS:',best['sampled_transition_pass'],flush=True)
    # Do not attempt deeper levels if preceding stage has no valid safe continuation.
    if not best['endpoint_pass'] or not best['sampled_transition_pass']:
        print('STOP_SEARCH: FIRST_UNVERIFIED_DESCENT_LEVEL',dz_mm,flush=True)
        break

report={'stage':'B407.153','scene_hash':sha,'start':start,'results':results,
        'deepest_sampled_verified_dz_mm':results[-1]['dz_mm'] if results[-1]['sampled_transition_pass'] else (results[-2]['dz_mm'] if len(results)>1 else 0),
        'target_bin_confirmed':False,'release_verified':False,'placement_verified':False,
        'continuous_path_certified':False,'dynamic_descent_verified':False,'physics_step':False,
        'scene_modified':False,'real_robot_connection':False,'torque_enable':False,'active_scale':0.0}
dst=OUT/'b407_153_bin1_descent_preflight.json';dst.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('========== B407.153 FINAL ==========',flush=True)
print('LEVELS_CHECKED:',len(results),flush=True)
print('DEEPER_LEVELS_ALL_PASS:',len(results)==7 and all(x['sampled_transition_pass'] for x in results),flush=True)
print('DEEPEST_VERIFIED_DZ_MM:',report['deepest_sampled_verified_dz_mm'],flush=True)
print('DYNAMIC_DESCENT: NOT_VERIFIED',flush=True)
print('RELEASE_VERIFIED: NO',flush=True)
print('PLACEMENT_VERIFIED: NO',flush=True)
print('SCENE_MODIFIED: NO',flush=True)
print('PHYSICS_STEP: FALSE',flush=True)
print('REAL_ROBOT_CONNECTION: NO',flush=True)
print('TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',dst,flush=True)
print('B407.153 COMPLETE',flush=True)
