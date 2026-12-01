#!/usr/bin/env python3
"""B410.10: batched, offline, collision-preserving endpoint search with RRT connector.

Uses immutable B410.1 Step-90 snapshots and B410.5 collision rules.
Does not move the robot or execute dynamics; EP56 frozen reference untouched.
This is deliberately *not* a contact-aware grasp planner: approach contacts remain forbidden.
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must equal 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import json, hashlib, importlib.util, math
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT = Path.cwd()
BASE = ROOT / 'outputs/b409_mujoco'
OUT = BASE / 'B410_10'; OUT.mkdir(parents=True, exist_ok=True)
SRC = BASE / 'B410_5/run.py'
R00 = BASE / 'B410_7/EP00_GEOMETRIC_ROUTE.json'
R18 = BASE / 'B410_5/EP18_GEOMETRIC_ROUTE.json'
B409_REF = BASE / 'B409_9/EP56/B409_9_EP56.json'
B409_FROZEN = BASE / 'B409_8/B409_8_EP56_YM2.py'
SCENE = BASE / 'B409_4/scene_b409_bin1_physical.xml'
AUDIT = BASE / 'B410_8/B410_8_FINAL.json'
PREV = BASE / 'B410_9/B410_9_FINAL.json'
REQUIRED = [SRC,R00,R18,B409_REF,B409_FROZEN,SCENE,AUDIT,PREV]
for ep in (0,18):
    REQUIRED += [BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz', BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb']
for p in REQUIRED: assert p.is_file(),f'MISSING_REQUIRED_FILE:{p}'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
hashes = {str(p): sha(p) for p in REQUIRED}
assert json.loads(B409_REF.read_text()).get('b611_phase') == 'COMPLETE', 'EP56_BASELINE_NOT_COMPLETE'
previous = json.loads(PREV.read_text())
assert len([c for c in previous['cases'] if c.get('episode') in (0,18) and c['status']=='NO_SAFE_DIRECT_ENDPOINT_REFINEMENT'])==2, 'B410_9_RESULT_MISMATCH'

spec = importlib.util.spec_from_file_location('b410_5_planner_readonly', SRC)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def measurements(w, q):
    w.d.qpos[w.qids[:5]]=q
    w.d.qpos[w.qids[5]]=w.gripper
    w.d.qvel[:]=0
    mujoco.mj_forward(w.m,w.d)
    f=w.d.geom_xpos[w.fid].copy()
    moving=w.d.geom_xpos[w.mid].copy()
    center=w.d.geom_xpos[w.object_id].copy()
    v=moving-f
    gap=float(np.linalg.norm(v))
    axis=v/max(1e-12,gap)
    rel=center-f
    longitudinal=float(np.dot(rel,axis))
    perpendicular=float(np.linalg.norm(rel-longitudinal*axis))
    midpoint=(f+moving)/2
    return {'axis':axis, 'mid':midpoint, 'center':center,
            'perp_mm':perpendicular*1000, 'gap_mm':gap*1000,
            'between':bool(0<=longitudinal<=gap)}

def safe_route(w, route):
    if np.max(np.abs(route[0]-w.start))>=1e-5: return False,'START_NOT_MATCHING'
    for i, q in enumerate(route):
        ok, why = w.check(q,True)
        if not ok:return False,f'WAYPOINT_{i}_{why}'
        if i and not w.segment_clear(route[i-1],q,ds=.0125):return False,f'SEGMENT_{i}_COLLISION'
    return True,None

def analyze(ep, path):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        w=mod.StaticPlanningWorld(snap, BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
    route=np.asarray(json.loads(path.read_text()),dtype=float)
    assert route.ndim==2 and route.shape[1]==5 and len(route)>1, 'ROUTE_SHAPE_INVALID'
    valid,reason=safe_route(w,route)
    assert valid,f'FROZEN_ROUTE_NOT_SAFE_EP{ep}_{reason}'
    start=route[-1].copy()
    base=measurements(w,start)
    low=w.lo+1e-5;high=w.hi-1e-5
    rng=np.random.default_rng(410100+ep)
    seeds=[start]
    for j in range(5):
        for dx in (-.15,.15):
            s=start.copy();s[j]+=dx;seeds.append(np.clip(s,low,high))
    # Deterministic broader seeds are a fallback, with bounded CPU.
    seeds += [np.clip(start+rng.normal(0,.17,5),low,high) for _ in range(4)]
    score_base=base['perp_mm']
    stats=Counter()
    goals={}
    checked=0
    # Each target is a collision-free standoff/approach candidate, never a grasp claim.
    # Both signed vertical and lateral offsets provide alternatives to the
    # B410.9 direct-line target while maintaining original jaw orientation.
    for h in (0.,.012,.025,.045,.060):
      for along in (-.015,0.,.015):
       for sideways in (-.012,.012):
        aim=w.objp+np.array([sideways,0.,h])+base['axis']*along
        for seed in seeds[:4]:
          checked+=1
          def residual(q):
              t=measurements(w,q)
              return np.r_[(t['mid']-aim),
                           (t['axis']-base['axis'])*.011,
                           (q-start)*.0018]
          try:
              opt=least_squares(residual,np.clip(seed,low,high),bounds=(low,high),max_nfev=45)
          except (ValueError,FloatingPointError):
              stats['IK_EXCEPTION']+=1;continue
          q=np.asarray(opt.x)
          t=measurements(w,q)
          if t['perp_mm'] > score_base-1.0:
              stats['NOT_IMPROVED']+=1;continue
          if not t['between']:
              stats['NOT_BETWEEN_JAWS']+=1;continue
          ok,why=w.check(q,True)
          if not ok:
              stats['ENDPOINT_'+str(why)]+=1;continue
          key=tuple(np.round(q,2))
          if key in goals:continue
          goals[key]={'q':q,'perp':t['perp_mm'],'h':h,'along':along,'sideways':sideways}
          stats['SAFE_IMPROVED_ENDPOINT']+=1
    ranked=sorted(goals.values(),key=lambda x:(x['perp'],float(np.linalg.norm(x['q']-start))))
    # Broader exploration is used only if truly safe endpoint candidates exist.
    rrt_attempts=0
    failures=Counter()
    selected=None
    for cand in ranked[:12]:
        rrt_attempts+=1
        if w.segment_clear(start,cand['q'],ds=.0125):
            connector=[start.tolist(),cand['q'].tolist()]
            how='DIRECT'
        else:
            connector, how=mod.rrt_connect(w,start,cand['q'],rng,iterations=1000,step=.10)
        if connector is None:
            failures[str(how)]+=1
            continue
        extended=np.vstack([route,np.asarray(connector[1:],dtype=float)])
        # Independently recompute every segment using the exact collision rule.
        whole_ok,why=safe_route(w,extended)
        if not whole_ok:
            failures[f'POSTVALIDATION_{why}']+=1
            continue
        endpoint=measurements(w,extended[-1])
        if endpoint['perp_mm']>=score_base-1.0:
            failures['POSTVALIDATION_NO_IMPROVEMENT']+=1
            continue
        outfile=OUT/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json'
        outfile.write_text(json.dumps(extended.tolist(),indent=2))
        selected={'status':'GLOBAL_CONNECTOR_PASS', 'route_file':str(outfile),
                  'connector_method':how,'path_waypoints':len(extended),
                  'improved_perp_mm':round(endpoint['perp_mm'],4),
                  'perp_reduction_mm':round(score_base-endpoint['perp_mm'],4),
                  'endpoint_between_jaws':endpoint['between'],
                  'endpoint_jaw_gap_mm':round(endpoint['gap_mm'],4),
                  'goal_height_offset_mm':cand['h']*1000,
                  'goal_along_offset_mm':cand['along']*1000,
                  'goal_lateral_offset_mm':cand['sideways']*1000}
        break
    result={'episode':ep,'original_waypoints':len(route),
            'original_endpoint_perp_mm':round(score_base,4),
            'original_route_revalidated':True, 'IK_attempts':checked,
            'candidate_stats':dict(stats),'safe_improved_goal_count':len(ranked),
            'rrt_attempts':rrt_attempts,'rrt_rejections':dict(failures),
            'collision_checks':w.collision_checks,'trajectory_executed':False,
            'grasp_lift_verified':False,
            'status':'NO_SAFE_IMPROVED_ENDPOINT' if not ranked else 'NO_GLOBAL_CONNECTOR_WITHIN_BUDGET'}
    if selected:result.update(selected)
    return result

cases=[]
for ep in (0,18,37,56,74):
    print(f'========== B410.10 EP{ep:02d} ==========',flush=True)
    try:
        if ep in (0,18):r=analyze(ep,R00 if ep==0 else R18)
        else:
            r={'episode':ep,'trajectory_executed':False,'grasp_lift_verified':False,
               'status':{37:'NO_VALID_GEOMETRIC_ROUTE_FROZEN',
                         56:'FROZEN_PHYSICAL_SUCCESS_UNMODIFIED',
                         74:'PRECONTACT_UNSAFE_UNMODIFIED'}[ep]}
    except Exception as exc:r={'episode':ep,'status':'ERROR','error':repr(exc)}
    cases.append(r)
    print('CASE:',json.dumps(r,ensure_ascii=False),flush=True)
for p in REQUIRED:assert sha(p)==hashes[str(p)],f'ORIGINAL_INPUT_CHANGED:{p}'
report={'stage':'B410.10','mode':'OFFLINE_BATCH_GLOBAL_ENDPOINT_CONNECT',
        'cases':cases,'source_hashes':hashes,'source_modified':False,
        'xml_modified':False,'real_robot_connection':False,
        'torque_enable':False,'active_scale':0.0,'grasp_lift_not_tested':True}
result_path=OUT/'B410_10_FINAL.json'
result_path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('========== B410.10 FINAL ==========',flush=True)
print('SAFE_IMPROVED_ENDPOINTS:',sum(x.get('status')=='GLOBAL_CONNECTOR_PASS' for x in cases),'/2')
print('EP56_FROZEN_REFERENCE_UNMODIFIED: YES')
print('GRASP_LIFT_SUCCESS: NOT_TESTED')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',result_path)
