#!/usr/bin/env python3
"""B410.12: immutable offline batch arm-pose + finger-contact feasibility search.

Five-case report: EP00/18 plan candidates; EP37 no route; EP56 and EP74 frozen.
No simulation stepping, robot IO, XML changes, or permission weakening.
Candidates are only geometrical hypotheses; not certified dynamic grasp paths.
"""
import os
assert os.getenv('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be exactly 0.0'
assert not os.getenv('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import hashlib, importlib.util, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import mujoco

BASE=Path.cwd()/'outputs/b409_mujoco'
OUT=BASE/'B410_12';OUT.mkdir(parents=True,exist_ok=True)
REQUIRED=[BASE/'B410_5/run.py',BASE/'B409_9/EP56/B409_9_EP56.json',BASE/'B409_8/B409_8_EP56_YM2.py',BASE/'B409_4/scene_b409_bin1_physical.xml']
for ep in (0,18):
    REQUIRED += [BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz',BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb',BASE/'B410_10'/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json']
for p in REQUIRED:assert p.is_file(),f'MISSING_INPUT:{p}'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputs={str(p):sha(p) for p in REQUIRED}
assert json.loads((BASE/'B409_9/EP56/B409_9_EP56.json').read_text()).get('b611_phase')=='COMPLETE','EP56_FROZEN_REFERENCE_FAILED'
spec=importlib.util.spec_from_file_location('b4105_readonly',REQUIRED[0]);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def geomname(m,g):return mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or f'geom_{g}'

def contact_state(w,baseline_pairs):
    m,d=w.m,w.d;fixed=[];moving=[];other_obj=[];env=[];support=0
    for c in d.contact[:d.ncon]:
        a,b=int(c.geom1),int(c.geom2)
        ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b]);pair=(min(a,b),max(a,b))
        if w.object_body in (ba,bb):
            other=b if ba==w.object_body else a
            body=int(m.geom_bodyid[other]);name=geomname(m,other)
            if body==0: support+=1
            elif name.startswith('fixed_jaw_sph_tip'): fixed.append(float(c.dist)*1000)
            elif name.startswith('moving_jaw_sph_tip'): moving.append(float(c.dist)*1000)
            else: other_obj.append((name,round(float(c.dist)*1000,4)))
        elif (ba==0)!=(bb==0) and pair not in baseline_pairs:
            env.append((geomname(m,a),geomname(m,b),round(float(c.dist)*1000,4)))
    return {'fixed_mm':fixed,'moving_mm':moving,'nonfinger':other_obj,'new_env':env,'support':support}

def geom(w):
    d=w.d;f=d.geom_xpos[w.fid];g=d.geom_xpos[w.mid];obj=d.geom_xpos[w.object_id]
    delta=g-f;gap=float(np.linalg.norm(delta));axis=delta/max(gap,1e-9)
    v=obj-f;along=float(v@axis)
    return {'perp_mm':round(float(np.linalg.norm(v-along*axis))*1000,4),
            'gap_mm':round(gap*1000,4),'between':bool(0<=along<=gap),
            'axis':axis.copy(),'mid':((f+g)/2).copy()}

def search(ep):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        w=mod.StaticPlanningWorld(snap,BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
    route=np.asarray(json.loads((BASE/'B410_10'/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json').read_text()),dtype=float)
    assert route.ndim==2 and route.shape[1]==5 and len(route)>1,'INVALID_ROUTE'
    assert np.max(abs(route[0]-w.start))<1e-5,'START_CHANGED'
    for i,q in enumerate(route):
        assert w.check(q),f'UNSAFE_WAYPOINT_{i}'
        if i:assert w.segment_clear(route[i-1],q,ds=.0125),f'UNSAFE_SEGMENT_{i}'
    seed=route[-1].copy();w.check(seed);base=geom(w)
    baseline_env=set(w.baseline_pairs)
    m,d=w.m,w.d;low=w.lo+1e-5;high=w.hi-1e-5
    gj=w.qids[5];j=w.jids[5];glo,ghi=map(float,m.jnt_range[j]) if m.jnt_limited[j] else (-math.pi,math.pi)
    g0=w.gripper
    # Three-dimensional midpoint IK with object-centered offsets, joint regularization,
    # and a mild orientation constraint; unlike B410.11 both arm and finger vary.
    offsets=[(x,y,z) for z in (-.015,0.,.015) for x in (-.012,0.,.012) for y in (-.012,0.,.012)]
    offsets.sort(key=lambda p:sum(abs(v) for v in p))
    counters=Counter();candidate_details=[];feasible=[];best_near=None
    for ix,off in enumerate(offsets):
        target=w.objp+np.asarray(off)
        for seed_id,init in enumerate((seed,np.clip(seed+np.array([.04,-.04,.04,0.,0.]),low,high))):
            def features(q):
                d.qpos[w.qids[:5]]=q;d.qpos[gj]=g0;d.qvel[:]=0
                mujoco.mj_forward(m,d)
                return geom(w)
            def resid(q):
                g=features(q)
                return np.r_[(g['mid']-target), (g['axis']-base['axis'])*.0075,(q-seed)*.0008]
            try:
                fit=least_squares(resid,np.clip(init,low+1e-6,high-1e-6),bounds=(low,high),max_nfev=45)
                q=fit.x.copy()
            except (ValueError,FloatingPointError):
                counters['IK_ERROR']+=1;continue
            g=features(q)
            if not g['between']:
                counters['OBJECT_OUTSIDE_JAWS']+=1;continue
            if not w.check(q):
                counters['UNSAFE_ARM_ENDPOINT']+=1;continue
            # do not require a direct connector; record route feasibility separately
            # and never claim arm-path safety based on endpoint alone.
            connector_safe=bool(w.segment_clear(seed,q,ds=.0125))
            counters['ARM_ENDPOINT_SAFE']+=1
            if connector_safe:counters['DIRECT_CONNECTOR_SAFE']+=1
            samples=[]
            # Both directions from original, with mid-range coverage; static FK only.
            gripper_values=np.unique(np.r_[np.linspace(glo,ghi,33),g0])
            for gv in gripper_values:
                d.qpos[w.qids[:5]]=q;d.qpos[gj]=float(gv);d.qvel[:]=0
                mujoco.mj_forward(m,d)
                c=contact_state(w,baseline_env)
                gg=geom(w)
                both=bool(c['fixed_mm'] and c['moving_mm'])
                max_pen=max([max(0.,-x) for x in c['fixed_mm']+c['moving_mm']],default=0.)
                safe_contact=bool(both and not c['new_env'] and not c['nonfinger'] and max_pen<=1.)
                if c['fixed_mm']:counters['FIXED_CONTACT_SAMPLES']+=1
                if c['moving_mm']:counters['MOVING_CONTACT_SAMPLES']+=1
                if both:counters['BOTH_CONTACT_SAMPLES']+=1
                if safe_contact:counters['SAFE_BOTH_SAMPLES']+=1
                samples.append({'gripper':round(float(gv),6),'fixed':len(c['fixed_mm']),'moving':len(c['moving_mm']),
                                'new_env':len(c['new_env']),'nonfinger':len(c['nonfinger']),
                                'max_finger_penetration_mm':round(max_pen,4),'perp_mm':gg['perp_mm'],
                                'safe_two_sided_geometry':safe_contact})
            candidate={'offset_m':list(off),'seed_id':seed_id,'q':q.tolist(),
                       'arm_endpoint_perp_mm':g['perp_mm'],'arm_endpoint_safe':True,
                       'direct_connector_safe':connector_safe,
                       'single_fixed_samples':sum(x['fixed']>0 for x in samples),
                       'single_moving_samples':sum(x['moving']>0 for x in samples),
                       'two_sided_samples':sum(x['fixed']>0 and x['moving']>0 for x in samples),
                       'safe_two_sided_samples':sum(x['safe_two_sided_geometry'] for x in samples),
                       'best_gripper':next((x for x in samples if x['safe_two_sided_geometry']),None)}
            candidate_details.append(candidate)
            if best_near is None or candidate['arm_endpoint_perp_mm']<best_near['arm_endpoint_perp_mm']:
                best_near=candidate
            if candidate['safe_two_sided_samples']:
                feasible.append(candidate)
    # A static double contact is never a grasp or a path; report separately.
    ranked=sorted(feasible,key=lambda x:(not x['direct_connector_safe'],x['arm_endpoint_perp_mm']))
    output={'episode':ep,'status':('STATIC_TWO_SIDED_CANDIDATE' if ranked else 'NO_STATIC_TWO_SIDED_CANDIDATE'),
            'original_route_waypoints':len(route),'original_route_revalidated':True,
            'original_endpoint_perp_mm':base['perp_mm'],'pose_offsets_tested':len(offsets),
            'candidate_pose_records':len(candidate_details),'safe_two_sided_pose_count':len(ranked),
            'safe_two_sided_direct_connector_count':sum(x['direct_connector_safe'] for x in ranked),
            'counts':dict(counters),'best_candidate':ranked[0] if ranked else None,
            'closest_collision_free_endpoint':best_near,'trajectory_executed':False,'grasp_lift_verified':False}
    (OUT/f'EP{ep:02d}_CANDIDATES.json').write_text(json.dumps(candidate_details,indent=2,ensure_ascii=False))
    return output

cases=[]
for ep in (0,18,37,56,74):
    print(f'========== B410.12 EP{ep:02d} ==========',flush=True)
    if ep in (0,18):
        try:r=search(ep)
        except Exception as ex:r={'episode':ep,'status':'ERROR','error':repr(ex),'trajectory_executed':False}
    else:
        r={'episode':ep,'status':{37:'NO_ROUTE_FROZEN',56:'FROZEN_PHYSICAL_SUCCESS_REFERENCE',74:'PRECONTACT_UNSAFE_FROZEN'}[ep],
           'trajectory_executed':False,'grasp_lift_verified':False}
    cases.append(r);print('CASE:',json.dumps(r,ensure_ascii=False),flush=True)
for p in REQUIRED:assert sha(p)==inputs[str(p)],f'IMMUTABLE_INPUT_CHANGED:{p}'
report={'stage':'B410.12','mode':'STATIC_ARM_AND_GRIPPER_SEARCH','cases':cases,'input_sha256':inputs,
        'source_modified':False,'xml_modified':False,'real_robot_connection':False,'torque_enable':False,
        'active_scale':0.0,'grasp_lift_success':'NOT_TESTED'}
file=OUT/'B410_12_FINAL.json';file.write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('========== B410.12 FINAL ==========',flush=True)
print('TWO_SIDED_STATIC_CANDIDATES:',sum(c.get('status')=='STATIC_TWO_SIDED_CANDIDATE' for c in cases),'/2')
print('GRASP_LIFT_SUCCESS: NOT_TESTED')
print('EP56_FROZEN_REFERENCE_UNMODIFIED: YES')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',file)
