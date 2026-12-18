#!/usr/bin/env python3
"""B410.11: OFFLINE contact-entry feasibility audit (NO dynamics, NO hardware).

Loads immutable B410.1 MuJoCo snapshots, exact live models, B410.10 routes.
For EP00 and EP18 independently revalidates entire zero-contact approach route,
then sweeps the finger joint at fixed arm/object poses, examining all contacts.
This is NOT proof of physical closure, force, grasp or lift.
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import json, hashlib, importlib.util, math
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco

ROOT=Path.cwd(); BASE=ROOT/'outputs/b409_mujoco'; OUT=BASE/'B410_11'; OUT.mkdir(parents=True,exist_ok=True)
SRC=BASE/'B410_5/run.py'
REF=BASE/'B409_9/EP56/B409_9_EP56.json'
FROZEN=BASE/'B409_8/B409_8_EP56_YM2.py'
SCENE=BASE/'B409_4/scene_b409_bin1_physical.xml'
PREV=BASE/'B410_10/B410_10_FINAL.json'
need=[SRC,REF,FROZEN,SCENE,PREV]
for ep in (0,18):
    need += [BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz',BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb',BASE/'B410_10'/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json']
for p in need: assert p.is_file(),f'MISSING_REQUIRED_FILE:{p}'
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in need}
assert json.loads(REF.read_text()).get('b611_phase')=='COMPLETE','FROZEN_EP56_NOT_COMPLETE'
prev=json.loads(PREV.read_text())
assert all(any(c.get('episode')==ep and c.get('status')=='GLOBAL_CONNECTOR_PASS' for c in prev['cases']) for ep in (0,18)),'B410_10_RESULT_MISMATCH'

spec=importlib.util.spec_from_file_location('b410_5_readonly',SRC)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def geom_name(m,gid):
    return mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(gid)) or f'geom_{gid}'

def classify_contacts(w):
    m,d=w.m,w.d; oid=w.object_id; obody=w.object_body
    out=[]
    for c in d.contact[:d.ncon]:
        a,b=int(c.geom1),int(c.geom2)
        ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
        has_obj=(ba==obody) != (bb==obody)
        if has_obj:
            other=b if ba==obody else a
            other_body=int(m.geom_bodyid[other]); other_name=geom_name(m,other)
            if other_body==0: kind='OBJECT_SUPPORT'
            elif other_name.startswith(('fixed_jaw_sph_tip','moving_jaw_sph_tip')):
                kind='FINGER_OBJECT'
            else: kind='NONFINGER_OBJECT'
        elif (ba==0) != (bb==0):kind='ROBOT_ENV'
        else:kind='OTHER'
        out.append({'kind':kind,'a':a,'b':b,'name_a':geom_name(m,a),'name_b':geom_name(m,b),
                    'distance_mm':round(float(c.dist)*1000,5),
                    'pair':[min(a,b),max(a,b)]})
    return out

def measure(w):
    f=w.d.geom_xpos[w.fid].copy(); g=w.d.geom_xpos[w.mid].copy(); obj=w.d.geom_xpos[w.object_id].copy()
    axis=g-f; gap=float(np.linalg.norm(axis)); axis/=max(1e-12,gap)
    rel=obj-f; along=float(rel@axis); perp=float(np.linalg.norm(rel-along*axis))
    return {'jaw_gap_mm':round(gap*1000,4),'center_perp_mm':round(perp*1000,4),
            'center_between_tips':bool(0<=along<=gap)}

def audit(ep):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        w=mod.StaticPlanningWorld(snap,BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
    route=np.asarray(json.loads((BASE/'B410_10'/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json').read_text()),dtype=float)
    assert route.ndim==2 and route.shape[1]==5 and len(route)>1,'INVALID_ROUTE'
    assert np.max(np.abs(route[0]-w.start))<1e-5,'ROUTE_START_CHANGED'
    for i,q in enumerate(route):
        ok,reason=w.check(q,True)
        assert ok,f'UNSAFE_WAYPOINT_{i}:{reason}'
        if i:assert w.segment_clear(route[i-1],q,ds=.0125),f'UNSAFE_SEGMENT_{i}'
    m,d=w.m,w.d
    q=route[-1];gidx=w.qids[5]; gjid=w.jids[5]
    lo,hi=tuple(float(x) for x in m.jnt_range[gjid]) if m.jnt_limited[gjid] else (-math.pi, math.pi)
    original=float(w.gripper)
    assert lo-1e-6<=original<=hi+1e-6,'GRIPPER_OUT_OF_RANGE'
    # Preserve original object pose and arm joints throughout. Pure FK/contact detection.
    d.qpos[w.qids[:5]]=q;d.qpos[gidx]=original;d.qvel[:]=0
    mujoco.mj_forward(m,d)
    baseline=classify_contacts(w)
    baseline_env={tuple(c['pair']) for c in baseline if c['kind']=='ROBOT_ENV'}
    initial=measure(w)
    samples=[]
    for direction,target in (('TO_LOW',lo),('TO_HIGH',hi)):
        for k,v in enumerate(np.linspace(original,target,25)):
            d.qpos[w.qids[:5]]=q; d.qpos[gidx]=float(v);d.qvel[:]=0
            mujoco.mj_forward(m,d)
            contacts=classify_contacts(w)
            new_env=[c for c in contacts if c['kind']=='ROBOT_ENV' and tuple(c['pair']) not in baseline_env]
            unwanted=[c for c in contacts if c['kind']=='NONFINGER_OBJECT']
            finger=[c for c in contacts if c['kind']=='FINGER_OBJECT']
            fixed=[c for c in finger if c['name_a'].startswith('fixed_jaw_sph_tip') or c['name_b'].startswith('fixed_jaw_sph_tip')]
            moving=[c for c in finger if c['name_a'].startswith('moving_jaw_sph_tip') or c['name_b'].startswith('moving_jaw_sph_tip')]
            # A contact state is a candidate only, not a success: reject dangerous penetrations.
            penetration=max([max(0.,-c['distance_mm']) for c in finger],default=0.)
            x={'direction':direction,'sample':k,'gripper_qpos':round(float(v),7),**measure(w),
               'fixed_tip_contact_count':len(fixed),'moving_tip_contact_count':len(moving),
               'nonfinger_object_count':len(unwanted),'new_robot_env_count':len(new_env),
               'finger_max_penetration_mm':round(penetration,5),
               'new_robot_env_pairs':[f"{c['name_a']} <-> {c['name_b']}" for c in new_env[:5]],
               'unwanted_object_pairs':[f"{c['name_a']} <-> {c['name_b']}" for c in unwanted[:5]],
               'two_sided_contact_geom_only':bool(fixed and moving),
               'limited_contact_candidate':bool(fixed and moving and not unwanted and not new_env and penetration<=1.0)}
            samples.append(x)
    valid=[x for x in samples if x['limited_contact_candidate']]
    two_sided=[x for x in samples if x['two_sided_contact_geom_only']]
    new_env=[x for x in samples if x['new_robot_env_count']]
    unwanted=[x for x in samples if x['nonfinger_object_count']]
    out={'episode':ep,'status':'STATIC_CONTACT_ENTRY_CANDIDATE' if valid else 'NO_STATIC_CONTACT_ENTRY_CANDIDATE',
         'path_waypoints':len(route),'full_path_clear':True,
         'endpoint_before_closure':initial,'original_gripper_qpos':original,
         'gripper_joint_range':[lo,hi], 'sweep_samples':len(samples),
         'two_sided_contact_samples':len(two_sided),
         'limited_contact_candidate_samples':len(valid),
         'new_env_collision_samples':len(new_env),'nonfinger_object_contact_samples':len(unwanted),
         'best_candidate':min(valid,key=lambda x:x['finger_max_penetration_mm']) if valid else None,
         'first_two_sided_contact':two_sided[0] if two_sided else None,
         'samples_json':str(OUT/f'EP{ep:02d}_CLOSURE_SWEEP.json'),
         'trajectory_executed':False,'grasp_lift_verified':False}
    (OUT/f'EP{ep:02d}_CLOSURE_SWEEP.json').write_text(json.dumps(samples,indent=2,ensure_ascii=False))
    return out

cases=[]
for ep in (0,18,37,56,74):
    print(f'========== B410.11 EP{ep:02d} ==========',flush=True)
    if ep in (0,18):
        try:r=audit(ep)
        except Exception as e:r={'episode':ep,'status':'ERROR','error':repr(e)}
    else:
        r={'episode':ep,'status':{37:'NO_ROUTE_FROZEN',56:'FROZEN_PHYSICAL_SUCCESS_REFERENCE',74:'PRECONTACT_UNSAFE_FROZEN'}[ep],
           'trajectory_executed':False,'grasp_lift_verified':False}
    cases.append(r)
    print('CASE:',json.dumps(r,ensure_ascii=False),flush=True)
for p in need:assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)],f'INPUT_MODIFIED:{p}'
report={'stage':'B410.11','type':'STATIC_CONTACT_ENTRY_ONLY','cases':cases,'input_sha256':hashes,
        'original_source_modified':False,'xml_modified':False,'trajectory_executed':False,
        'grasp_lift_verified':False,'active_scale':0.0,'real_robot_connection':False}
path=OUT/'B410_11_FINAL.json';path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('========== B410.11 FINAL ==========',flush=True)
print('SAFE_STATIC_CONTACT_ENTRY_CANDIDATES:',sum(c.get('status')=='STATIC_CONTACT_ENTRY_CANDIDATE' for c in cases),'/2')
print('GRASP_LIFT_SUCCESS: NOT_TESTED')
print('EP56_FROZEN_REFERENCE_UNMODIFIED: YES')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',path)
