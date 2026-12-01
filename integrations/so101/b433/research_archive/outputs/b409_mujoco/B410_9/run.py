#!/usr/bin/env python3
"""B410.9: read-only 5-episode batch endpoint refinement, no dynamics/hardware.

Reuses B410.5 StaticPlanningWorld and B410.8 checked routes; optimizes only
EP00/EP18 endpoint geometry, then requires all existing collision constraints
and an interpolated *direct connector* from the certified route endpoint.
New outputs are separate. No contact bypass and no physical-success claim.
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import hashlib, importlib.util, json, math, time
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT=Path.cwd(); BASE=ROOT/'outputs/b409_mujoco'; OUT=BASE/'B410_9';OUT.mkdir(parents=True,exist_ok=True)
SRC=BASE/'B410_5/run.py'; SCENE=BASE/'B409_4/scene_b409_bin1_physical.xml'
REF=BASE/'B409_9/EP56/B409_9_EP56.json'; FROZEN=BASE/'B409_8/B409_8_EP56_YM2.py'
R00=BASE/'B410_7/EP00_GEOMETRIC_ROUTE.json';R18=BASE/'B410_5/EP18_GEOMETRIC_ROUTE.json'
AUD=BASE/'B410_8/B410_8_FINAL.json'
FILES=[SRC,SCENE,REF,FROZEN,R00,R18,AUD]
for ep in (0,18,37,56,74):
    FILES += [BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz',BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb']
for p in FILES:assert p.is_file(),f'MISSING_INPUT: {p}'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
hashes={str(p):sha(p) for p in FILES}
assert json.loads(REF.read_text()).get('b611_phase')=='COMPLETE','FROZEN_EP56_REFERENCE_NOT_COMPLETE'
aud=json.loads(AUD.read_text());prior={int(x['episode']):x for x in aud['cases']}
for ep in (0,18):assert prior[ep].get('route_static_clear') is True,f'B410_8_ROUTE_NOT_CLEAR_EP{ep}'
spec=importlib.util.spec_from_file_location('b4105_readonly',SRC)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def features(w,q):
    w.d.qpos[w.qids[:5]]=q;w.d.qpos[w.qids[5]]=w.gripper;w.d.qvel[:]=0
    mujoco.mj_forward(w.m,w.d)
    f=w.d.geom_xpos[w.fid].copy();moving=w.d.geom_xpos[w.mid].copy()
    center=w.d.geom_xpos[w.object_id].copy();axis=moving-f
    gap=float(np.linalg.norm(axis));u=axis/max(gap,1e-12)
    rel=center-f;long=float(np.dot(rel,u));perp=float(np.linalg.norm(rel-long*u))
    midpoint=(f+moving)/2
    # Object center to jaw centerline is the perpendicular metric; object
    # half-extent along the jaw axis is not a tolerance on this metric.
    return {'fixed':f,'moving':moving,'center':center,'mid':midpoint,'unit':u,
            'gap_mm':gap*1000,'perp_mm':perp*1000,'long_mm':long*1000,
            'between':bool(0<=long<=gap),'mid_center_mm':float(np.linalg.norm(center-midpoint)*1000)}

def scan(ep,routepath):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        w=mod.StaticPlanningWorld(snap,BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
    route=np.asarray(json.loads(routepath.read_text()),dtype=float)
    assert route.ndim==2 and route.shape[1]==5 and len(route)>=2
    assert np.max(np.abs(route[0]-w.start))<1e-5
    for j,q in enumerate(route):
        ok,why=w.check(q,True)
        assert ok,f'ROUTE_WAYPOINT_COLLISION_EP{ep}_{j}: {why}'
        if j: assert w.segment_clear(route[j-1],q,ds=.0125),f'ROUTE_SEGMENT_COLLISION_EP{ep}_{j}'
    q0=route[-1].copy();base=features(w,q0)
    lo=w.lo+1e-5;hi=w.hi-1e-5
    rng=np.random.default_rng(410900+ep)
    seeds=[q0]
    for j in range(5):
        for dv in (-.1,.1):
            q=q0.copy();q[j]+=dv;seeds.append(np.clip(q,lo,hi))
    candidates=[];counts=Counter()
    # Original object pose remains fixed in the static planning world.
    # Evaluate a range of jaw midpoints and heights; contact at any point
    # of this *approach* connector is forbidden by unchanged w.check().
    for height in (0.,.012,.024):
      for along in (-.012,0.,.012):
        aim=w.objp+np.array([0.,0.,height])+base['unit']*along
        for start in seeds[:7]:
          def residual(q):
              t=features(w,q)
              # Target centerline placement, retain approximate original
              # jaw direction and avoid giant joint motion.
              return np.r_[(t['mid']-aim)*1.0,
                           (t['unit']-base['unit'])*.012,
                           (q-q0)*.002]
          try:
              opt=least_squares(residual,np.clip(start,lo,hi),bounds=(lo,hi),max_nfev=55)
          except (ValueError,FloatingPointError):
              counts['IK_EXCEPTION']+=1;continue
          q=np.asarray(opt.x);t=features(w,q)
          # Compare against baseline on true object-to-jaw-axis distance.
          if t['perp_mm']>=base['perp_mm']-1.0:
              counts['NO_MEANINGFUL_ENDPOINT_IMPROVEMENT']+=1;continue
          ok,reason=w.check(q,True)
          if not ok:
              counts['ENDPOINT_'+str(reason)]+=1;continue
          if not w.segment_clear(q0,q,ds=.0125):
              counts['CONNECTOR_COLLISION']+=1;continue
          # Recompute after collision checks, which leave FK at intermediate states.
          t=features(w,q)
          if not t['between']:
              counts['NOT_BETWEEN_JAWS']+=1;continue
          counts['SAFE_DIRECT_CONNECTOR']+=1
          candidates.append((t['perp_mm'],float(np.linalg.norm(q-q0)),q,t,height,along))
    candidates.sort(key=lambda x:(x[0],x[1]))
    result={'episode':ep,'original_path_waypoints':len(route),
            'route_static_clear':True,'original_endpoint_perp_mm':round(base['perp_mm'],4),
            'original_endpoint_between_jaws':base['between'],
            'original_endpoint_gap_mm':round(base['gap_mm'],4),
            'candidate_stats':dict(counts), 'trajectory_executed':False,'grasp_lift_verified':False}
    if candidates:
        perp,dis,q,t,height,along=candidates[0]
        newroute=np.vstack([route,q])
        outfile=OUT/f'EP{ep:02d}_ENDPOINT_REFINED_ROUTE.json'
        outfile.write_text(json.dumps(newroute.tolist(),indent=2))
        result.update({'status':'REFINED_STATIC_CONNECTOR_PASS',
                       'improved_perp_mm':round(perp,4),
                       'perp_reduction_mm':round(base['perp_mm']-perp,4),
                       'final_between_jaws':t['between'],
                       'final_gap_mm':round(t['gap_mm'],4),
                       'joint_connector_rad':round(dis,6),
                       'goal_height_offset_mm':round(height*1000,2),
                       'goal_along_axis_offset_mm':round(along*1000,2),
                       'refined_route_file':str(outfile)})
    else:result['status']='NO_SAFE_DIRECT_ENDPOINT_REFINEMENT'
    return result

cases=[]
for ep in (0,18,37,56,74):
    print(f'========== B410.9 EP{ep:02d} ==========',flush=True)
    try:
        if ep in (0,18): r=scan(ep,R00 if ep==0 else R18)
        else:
            r={'episode':ep,'trajectory_executed':False,'grasp_lift_verified':False,
               'status':{37:'NO_GEOMETRIC_ROUTE_UNCHANGED',56:'FROZEN_PHYSICAL_SUCCESS_UNMODIFIED',
                         74:'PRECONTACT_UNSAFE_UNCHANGED'}[ep]}
    except Exception as e:r={'episode':ep,'status':'ERROR','error':repr(e)}
    cases.append(r);print('CASE:',json.dumps(r,ensure_ascii=False),flush=True)
for p in FILES:assert sha(p)==hashes[str(p)],f'INPUT_MODIFIED: {p}'
result={'stage':'B410.9','scope':'OFFLINE_ENDPOINT_REFINEMENT_NO_DYNAMICS',
        'cases':cases,'input_sha256':hashes,'original_source_modified':False,
        'xml_modified':False,'active_scale':0.0,'real_robot_connection':False,
        'torque_enable':False,'grasp_lift_success_not_tested':True}
out=OUT/'B410_9_FINAL.json';out.write_text(json.dumps(result,indent=2,ensure_ascii=False))
print('========== B410.9 FINAL ==========',flush=True)
print('REFINED_ENDPOINTS:',sum(x.get('status')=='REFINED_STATIC_CONNECTOR_PASS' for x in cases),'/2')
print('EP56_FROZEN_REFERENCE_UNMODIFIED: YES')
print('GRASP_LIFT_SUCCESS: NOT_TESTED')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',out)
