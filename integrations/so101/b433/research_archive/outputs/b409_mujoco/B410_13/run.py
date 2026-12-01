#!/usr/bin/env python3
"""B410.13 read-only batch audit: fixed-jaw/object geometry and side-specific contact.
Uses B410.12 safe candidate q vectors and B410.1 Step90 snapshots.
No replay, physics step, modification, permissive collision filtering or hardware IO.
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must equal 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco

BASE=Path.cwd()/'outputs/b409_mujoco'; OUT=BASE/'B410_13'; OUT.mkdir(parents=True,exist_ok=True)
REQUIRED=[]
for ep in [0,18,56]:
    REQUIRED += [BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz',BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb']
for ep in [0,18]: REQUIRED += [BASE/'B410_12'/f'EP{ep:02d}_CANDIDATES.json']
for p in REQUIRED: assert p.is_file(),f'MISSING: {p}'
oldhash={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in REQUIRED}

def geomname(m,g):
    return mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or f'geom_{g}'

def obj_distance(m,d,tip,oid):
    """Signed distance from sphere tip surface to box object surface; fallback for non-box."""
    center=d.geom_xpos[tip]; obj=d.geom_xpos[oid]
    r=float(m.geom_size[tip,0])
    kind=int(m.geom_type[oid]);box=int(mujoco.mjtGeom.mjGEOM_BOX)
    if kind==box:
        local=d.geom_xmat[oid].reshape(3,3).T@(center-obj)
        half=m.geom_size[oid,:3]; q=np.abs(local)-half
        dist=float(np.linalg.norm(np.maximum(q,0.0))+min(max(q),0.0)-r)
        return round(dist*1000,5),'SPHERE_TO_ORIENTED_BOX_SURFACE'
    return round((float(np.linalg.norm(center-obj))-r)*1000,5),'CENTER_PROXY_NOT_SURFACE'

def run(ep):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        m=mujoco.MjModel.from_binary_path(str((BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb').resolve()))
        d=mujoco.MjData(m);d.qpos[:]=snap['qpos'];d.qvel[:]=snap['qvel'];d.ctrl[:]=snap['ctrl']
    names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
    qids=[int(m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)]) for n in names]
    obj=int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom'))
    fixed=[int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}')) for i in (1,2,3)]
    moving=[int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}')) for i in (1,2,3)]
    assert min(fixed+moving+[obj])>=0,'MISSING_GEOM'
    gripper_id=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'gripper')
    lo,hi=map(float,m.jnt_range[gripper_id]) if bool(m.jnt_limited[gripper_id]) else (-math.pi,math.pi)
    gv=np.linspace(lo,hi,33)
    original_q=d.qpos[qids].copy(); mujoco.mj_forward(m,d)
    start_contact=[]
    for c in d.contact[:d.ncon]:
        a,b=int(c.geom1),int(c.geom2)
        if obj in (a,b) and (a in fixed+moving or b in fixed+moving):
            start_contact.append({'geoms':[geomname(m,a),geomname(m,b)],'penetration_mm':round(max(0.0,-float(c.dist))*1000,4)})
    if ep==56:
        poses=[{'q':original_q[:5].tolist(),'source':'FROZEN_STEP90_REFERENCE'}]
    else:
        poses=json.loads((BASE/'B410_12'/f'EP{ep:02d}_CANDIDATES.json').read_text())
    reports=[]
    for idx,p in enumerate(poses):
        q=np.asarray(p['q'],dtype=float)
        best=None
        for grip in (gv if ep!=56 else [float(original_q[5])]):
            d.qpos[qids[:5]]=q; d.qpos[qids[5]]=grip; d.qvel[:]=0
            mujoco.mj_forward(m,d)
            fd=[obj_distance(m,d,g,obj) for g in fixed]
            md=[obj_distance(m,d,g,obj) for g in moving]
            closest_f=min(x[0] for x in fd);closest_m=min(x[0] for x in md)
            contacts={'fixed':0,'moving':0,'nonfinger':0,'new_env':0}
            for c in d.contact[:d.ncon]:
                a,b=int(c.geom1),int(c.geom2)
                if obj not in (a,b): continue
                other=b if a==obj else a
                if other in fixed:contacts['fixed']+=1
                elif other in moving:contacts['moving']+=1
                elif int(m.geom_bodyid[other])!=0:contacts['nonfinger']+=1
            score=(max(closest_f,0.0),max(closest_m,0.0),abs(closest_f)+abs(closest_m))
            x={'gripper_qpos_rad':round(float(grip),6),'fixed_tip_clearance_mm':[v[0] for v in fd],
               'moving_tip_clearance_mm':[v[0] for v in md], 'fixed_min_signed_mm':closest_f,
               'moving_min_signed_mm':closest_m,'contacts':contacts,'distance_method':fd[0][1]}
            if best is None or score<best[0]:best=(score,x)
        out=dict(best[1]);out['pose_index']=idx;out['arm_q']=q.tolist()
        reports.append(out)
    reports.sort(key=lambda x:(max(0,x['fixed_min_signed_mm']),max(0,x['moving_min_signed_mm'])))
    selected=reports[0] if reports else None
    case={'episode':ep,'candidate_poses':len(poses),'start_finger_contacts':start_contact,
          'geometry_type':int(m.geom_type[obj]),'geometry_name':geomname(m,obj),
          'min_fixed_signed_clearance_mm':min((x['fixed_min_signed_mm'] for x in reports),default=None),
          'min_moving_signed_clearance_mm':min((x['moving_min_signed_mm'] for x in reports),default=None),
          'closest_joint_candidate':selected,
          'status':'FROZEN_REFERENCE_AUDIT_ONLY' if ep==56 else 'FIXED_FINGER_GEOMETRY_MEASURED',
          'dynamics_executed':False,'grasp_verified':False}
    (OUT/f'EP{ep:02d}_FINGER_GEOMETRY.json').write_text(json.dumps(reports,indent=2,ensure_ascii=False))
    return case

cases=[]
for ep in (0,18,56):
    print(f'========== B410.13 EP{ep:02d} ==========',flush=True)
    case=run(ep);cases.append(case);print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
for p in REQUIRED:assert hashlib.sha256(p.read_bytes()).hexdigest()==oldhash[str(p)],'INPUT_MODIFIED:'+str(p)
result=OUT/'B410_13_FINAL.json';result.write_text(json.dumps({'cases':cases,'input_hashes':oldhash,'simulation_steps':0,'source_modified':False,'xml_modified':False,'active_scale':0.0,'hardware_connection':False},indent=2,ensure_ascii=False))
print('========== B410.13 FINAL ==========')
print('EPISODES_AUDITED: 3; PHYSICS_STEPS: 0; EP56_FROZEN: YES')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',result)
