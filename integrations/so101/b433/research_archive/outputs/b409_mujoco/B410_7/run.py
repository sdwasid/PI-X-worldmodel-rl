#!/usr/bin/env python3
"""B410.7: offline-only unified grasp geometry & RRT batch regression.

No controller, real robot, physical dynamics, or scene modification.
Preserves EP18 B410.5 route and EP56 frozen complete baseline.
Handles episodes with existing robot-object contact as PRECONTACT (no unsafe whitelist).
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be exactly 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import json, hashlib, importlib.util, time, math
from collections import Counter
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT=Path.cwd()
BASE=ROOT/'outputs/b409_mujoco'
OUT=BASE/'B410_7'; OUT.mkdir(parents=True,exist_ok=True)
SRC=BASE/'B410_5/run.py'
SCENE=BASE/'B409_4/scene_b409_bin1_physical.xml'
FROZEN=BASE/'B409_8/B409_8_EP56_YM2.py'
REF=BASE/'B409_9/EP56/B409_9_EP56.json'
EP18=BASE/'B410_5/EP18_GEOMETRIC_ROUTE.json'
INPUTS=[SRC,SCENE,FROZEN,REF,EP18]
for p in INPUTS: assert p.is_file(),f'MISSING_REQUIRED_FILE: {p}'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
original_hashes={str(p):sha(p) for p in INPUTS}
assert json.loads(REF.read_text()).get('b611_phase')=='COMPLETE','FROZEN_EP56_NOT_COMPLETE'
spec=importlib.util.spec_from_file_location('b410_5_readonly',SRC)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

# Collision tests call B410.5's unchanged, support-aware StaticPlanningWorld.check.
# Unlike previous batches, we do NOT classify every scene contact as a robot contact.
def geom_name(m,g):
    return mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or f'geom_{g}'
def contact_audit(w, top=8):
    cands=[]
    for c in w.d.contact[:w.d.ncon]:
        a,b=int(c.geom1),int(c.geom2)
        ba,bb=int(w.m.geom_bodyid[a]),int(w.m.geom_bodyid[b])
        if w.object_body in (ba,bb):
            other=bb if ba==w.object_body else ba
            if other in (0,w.object_body): continue
            cat='ROBOT_OBJECT_CONTACT'
        elif (ba==0)!=(bb==0):
            if (min(a,b),max(a,b)) in w.baseline_pairs:continue
            cat='NEW_ROBOT_WORLD_CONTACT'
        else:continue
        cands.append({'class':cat,'geoms':[geom_name(w.m,a),geom_name(w.m,b)],
                      'geom_ids':[a,b],'penetration_mm':round(max(0.,-float(c.dist)*1000),5)})
    cands.sort(key=lambda x:x['penetration_mm'],reverse=True)
    return cands[:top]

def candidate_search(w, ep, extra=False):
    """Explore *pregrasp* and grasp targets, always using actual jaw geometry.

    A collision-free standoff pose is NOT reported as a successful grasp pose.
    Goal is a gap between grasp point and environmental obstacles; no contact bypass.
    """
    m,d=w.m,w.d
    lo=w.lo+1e-5;hi=w.hi-1e-5
    rng=np.random.default_rng(410700+ep+(100 if extra else 0))
    heights=[0.008,0.018,0.030] if not extra else [0.004,0.012,0.024,0.042,0.060]
    offsets=[0.003] if not extra else [0.003,0.015,0.030,0.050]
    seeds=[w.start.copy()]
    for j in (0,1,2,3,4):
        for dv in (-0.20,0.20):
            q=w.start.copy();q[j]+=dv;seeds.append(np.clip(q,lo,hi))
    if extra:
        # Global seeds can escape local IK basins; deterministic, bounded.
        for _ in range(5): seeds.append(rng.uniform(lo,hi))
    # Preserve candidate diversity by keeping at most one per target+near-identical q.
    accepted=[]; stats=Counter(); blockers=Counter(); examples={}
    tested=0
    for axis in (0,1):
      for sign in (-1,1):
       for height in heights:
        for off in offsets:
         tested+=1
         target=w.objp+w.objr@(np.eye(3)[axis]*(sign*(float(m.geom_size[w.object_id,axis])+off)) + np.array([0.,0.,height]))
         side=w.objr[:,axis]*(-sign)
         def features(q):
             d.qpos[w.qids[:5]]=q
             d.qpos[w.qids[5]]=w.gripper
             mujoco.mj_forward(m,d)
             f=d.geom_xpos[w.fid].copy();v=d.geom_xpos[w.mid].copy()
             return f,v,v-f
         def residual(q):
             f,v,ax=features(q)
             cross=ax-np.dot(ax,side)*side
             back=max(0.,0.025-np.dot(ax,side))
             return np.r_[(f-target),cross*0.7,[back*0.5],(q-w.start)*0.001]
         for q0 in seeds:
          try:
             opt=least_squares(residual,np.clip(q0,lo,hi),bounds=(lo,hi),max_nfev=(55 if extra else 65))
          except (ValueError,FloatingPointError):
             stats['SOLVER_EXCEPTION']+=1;continue
          q=np.asarray(opt.x)
          f,v,vec=features(q)
          pos=float(np.linalg.norm(f-target)*1000)
          ax=float(np.linalg.norm(vec-np.dot(vec,side)*side)*1000)
          opening=float(np.dot(vec,side)*1000)
          if not (pos<=8 and ax<=14 and opening>=20):
             stats['GEOMETRY_MISS']+=1;continue
          stats['GEOMETRICALLY_ELIGIBLE']+=1
          ok,reason=w.check(q,True)
          if not ok:
             stats[reason or 'UNKNOWN_REJECTION']+=1
             hits=contact_audit(w)
             for h in hits:
                 key=f"{h['class']}:{h['geoms'][0]} <-> {h['geoms'][1]}"
                 blockers[key]+=1;examples.setdefault(key,h)
             continue
          stats['SAFE_ENDPOINT']+=1
          if any(np.max(np.abs(q-x['q']))<0.025 for x in accepted):continue
          # Goal type is explicit: larger off is a pregrasp pose, not actual grasp.
          info={'axis':axis,'side':sign,'height_mm':height*1000,
                'standoff_mm':off*1000,'goal_role':'PREGRASP' if off>0.003001 else 'GRASP_GEOMETRIC',
                'fixed_error_mm':pos,'jaw_axis_error_mm':ax,
                'joint_distance_rad':float(np.linalg.norm(q-w.start)),
                'q':q.copy()}
          accepted.append(info)
         # First safe candidate per axis/side still allow diversity.
    accepted.sort(key=lambda x:(x['goal_role']!='GRASP_GEOMETRIC',x['fixed_error_mm']+0.5*x['jaw_axis_error_mm']+x['joint_distance_rad']))
    report={'target_groups_tested':tested,'stats':dict(stats),
            'top_collision_pairs':[{'pair':k,'count':v,'example':examples[k]} for k,v in blockers.most_common(12)],
            'safe_goal_count':len(accepted),'goal_types':dict(Counter(x['goal_role'] for x in accepted))}
    return accepted,report

def check_route(w,route):
    r=np.asarray(route,dtype=float)
    assert r.ndim==2 and r.shape[1]==5 and len(r)>=2,'INVALID_EP18_ROUTE_SHAPE'
    assert np.max(np.abs(r[0]-w.start))<1e-5,'EP18_START_SNAPSHOT_MISMATCH'
    for j,q in enumerate(r):
        ok,why=w.check(q,True)
        if not ok: return False,{'waypoint':j,'reason':why,'hits':contact_audit(w)}
        if j>0 and not w.segment_clear(r[j-1],q):
            return False,{'segment':j-1,'reason':'SEGMENT_COLLISION'}
    return True,{'validated_waypoints':len(r),'full_segment_interpolation_checked':True}

def run_one(ep):
    snapfile=BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz'
    model=BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'
    with np.load(snapfile) as snap:
        w=base.StaticPlanningWorld(snap,model)
    ok,reason=w.check(w.start,True)
    initial_hits=contact_audit(w)
    case={'episode':ep,'snapshot_step':90,'start_ok':bool(ok),'start_reason':reason,
          'initial_hits':initial_hits,'start_support_contacts':len(w.initial_object_support),
          'path_found':False,'trajectory_executed':False,'grasp_lift_verified':False}
    if ep==56:
        case.update({'status':'FROZEN_PHYSICAL_SUCCESS_REFERENCE',
                     'physical_reference_complete':True,'planner_attempted':False,
                     'note':'Existing robot-object contact at step 90; original successful B409 reference is preserved.'})
        return case
    if ep==74 and not ok:
        case.update({'status':'PRECONTACT_UNSAFE_START','planner_attempted':False,
                     'note':'Do not silently ignore initial jaw-object contact or teleport robot.'})
        return case
    if not ok:
        case.update({'status':'UNSAFE_START','planner_attempted':False})
        return case
    if ep==18:
        route=json.loads(EP18.read_text())
        valid,detail=check_route(w,route)
        case.update({'status':'FROZEN_ROUTE_REVALIDATED' if valid else 'FROZEN_ROUTE_REGRESSION',
                     'planner_attempted':False,'path_found':valid,'path_waypoints':len(route),
                     'route_validation':detail,'route_source':'B410_5/EP18_GEOMETRIC_ROUTE.json'})
        if not valid:raise RuntimeError('EP18_FROZEN_ROUTE_FAILED_STRICT_REVALIDATION: '+json.dumps(detail,ensure_ascii=False))
        return case
    # EP00/37 only. Start with old target group, expand on failure. No per-episode
    # hardcoded geometry edits, relaxed collisions, or replacement obstacles.
    route=None;selected=None;all_reports=[];rrt_reasons=Counter()
    for extra in (False,True):
        goals,stats=candidate_search(w,ep,extra=extra)
        all_reports.append({'mode':'EXPANDED' if extra else 'BASE',**stats})
        # bounded RRT budget; route existence and collision checks are separate.
        for i,goal in enumerate(goals[:12]):
            path,why=base.rrt_connect(w,w.start,goal['q'],
                np.random.default_rng(41070+ep*100+i+(1000 if extra else 0)),
                iterations=500,step=0.12)
            rrt_reasons[why]+=1
            if path is not None:
                route=path;selected={k:v for k,v in goal.items() if k!='q'}
                break
        if route:break
    case.update({'status':'PATH_FOUND' if route else 'NO_VALID_PATH',
                 'planner_attempted':True,'candidate_passes':all_reports,
                 'rrt_result_counts':dict(rrt_reasons),
                 'selected_goal':selected,'path_found':route is not None,
                 'path_waypoints':len(route) if route else 0})
    if route:
        pathfile=OUT/f'EP{ep:02d}_GEOMETRIC_ROUTE.json'
        pathfile.write_text(json.dumps(route,indent=2))
        case['route_file']=str(pathfile)
    return case

def main():
    cases=[];t0=time.time()
    for ep in (0,18,37,56,74):
        print(f'========== B410.7 EP{ep:02d} ==========',flush=True)
        try: case=run_one(ep)
        except Exception as exc:
            case={'episode':ep,'status':'ERROR','error':f'{type(exc).__name__}: {exc}',
                  'path_found':False,'trajectory_executed':False,'grasp_lift_verified':False}
        cases.append(case)
        print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
    for p in INPUTS: assert sha(p)==original_hashes[str(p)],f'FROZEN_INPUT_MODIFIED: {p}'
    report={'stage':'B410.7','scope':'UNIFIED_OFFLINE_GEOMETRIC_PLANNING',
            'episodes':cases,'inputs_sha256':original_hashes,
            'new_geometric_routes':sum(x.get('path_found',False) and x.get('episode') in (0,37) for x in cases),
            'all_paths_including_ep18':sum(x.get('path_found',False) for x in cases),
            'physical_grasp_lift_success_not_tested':True,
            'active_scale':0.0,'real_robot_connection':False,'torque_enable':False,
            'elapsed_seconds':round(time.time()-t0,2)}
    result=OUT/'B410_7_FINAL.json';result.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('========== B410.7 FINAL ==========',flush=True)
    print('EP18_ROUTE_REVALIDATED:',cases[1]['status']=='FROZEN_ROUTE_REVALIDATED',flush=True)
    print('EP56_FROZEN_REFERENCE_UNCHANGED:',cases[3]['status']=='FROZEN_PHYSICAL_SUCCESS_REFERENCE',flush=True)
    print('NEW_GEOMETRIC_PATHS_EP00_EP37:',report['new_geometric_routes'],'/2',flush=True)
    print('TOTAL_GEOMETRIC_PATHS_EXCLUDING_PRECONTACT:',report['all_paths_including_ep18'],'/3',flush=True)
    print('GRASP_LIFT_SUCCESS: NOT_TESTED',flush=True)
    print('ORIGINAL_SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE',flush=True)
    print('RESULT_JSON:',result,flush=True)

if __name__=='__main__':main()
