#!/usr/bin/env python3
"""B410.14: object-face fixed-finger precontact goals, collision-aware, batch EP00/18.
No physics steps, no source/model mutation, no hardware. No grasp-success claims.
"""
import os
assert os.getenv('ACTIVE_SCALE') == '0.0', 'REQUIRE_ACTIVE_SCALE_ZERO'
assert not os.getenv('HARDWARE_APPROVED'), 'UNSET_HARDWARE_APPROVED'
import hashlib, importlib.util, json, math
from collections import Counter
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares

BASE = Path.cwd()/'outputs/b409_mujoco'
OUT = BASE/'B410_14'; OUT.mkdir(parents=True,exist_ok=True)
SRC = BASE/'B410_5/run.py'
REQUIRED = [SRC, BASE/'B409_9/EP56/B409_9_EP56.json', BASE/'B409_8/B409_8_EP56_YM2.py', BASE/'B409_4/scene_b409_bin1_physical.xml']
for ep in (0,18):
    REQUIRED += [BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz', BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb', BASE/'B410_10'/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json', BASE/'B410_12'/f'EP{ep:02d}_CANDIDATES.json']
for p in REQUIRED: assert p.is_file(),f'MISSING_INPUT:{p}'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
hashes={str(p):sha(p) for p in REQUIRED}
assert json.loads(REQUIRED[1].read_text()).get('b611_phase')=='COMPLETE','EP56_REFERENCE_NOT_COMPLETE'
spec=importlib.util.spec_from_file_location('b4105_readonly',SRC)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def signed_clearance(m,d,gid,object_id):
    """Signed surface-to-surface distance in metres (sphere tip vs oriented box)."""
    assert int(m.geom_type[object_id])==int(mujoco.mjtGeom.mjGEOM_BOX),'EXPECTED_BOX_OBJECT'
    assert int(m.geom_type[gid])==int(mujoco.mjtGeom.mjGEOM_SPHERE),'EXPECTED_SPHERE_FINGER'
    local=d.geom_xmat[object_id].reshape(3,3).T @ (d.geom_xpos[gid]-d.geom_xpos[object_id])
    delta=np.abs(local)-m.geom_size[object_id,:3]
    dist=np.linalg.norm(np.maximum(delta,0))+min(float(max(delta)),0.0)
    return float(dist-m.geom_size[gid,0])

def run(ep):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        w=mod.StaticPlanningWorld(snap,BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
    original=np.asarray(json.loads((BASE/'B410_10'/f'EP{ep:02d}_GLOBAL_ENDPOINT_ROUTE.json').read_text()),dtype=float)
    assert original.ndim==2 and original.shape[1]==5 and len(original)>1,'BAD_ORIGINAL_ROUTE'
    assert np.max(np.abs(original[0]-w.start))<1e-5,'START_MISMATCH'
    for i,q in enumerate(original):
        assert w.check(q),f'FROZEN_WAYPOINT_UNSAFE_{i}'
        if i: assert w.segment_clear(original[i-1],q,ds=.0125),f'FROZEN_SEGMENT_UNSAFE_{i}'
    m,d=w.m,w.d
    objid=w.object_id
    fixed=[mod.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)]
    moving=[mod.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)]
    q0=original[-1].copy();low=w.lo+1e-5;high=w.hi-1e-5
    candidates=json.loads((BASE/'B410_12'/f'EP{ep:02d}_CANDIDATES.json').read_text())
    seeds=[q0.copy()]
    for item in candidates:
        if item.get('arm_endpoint_safe') and item.get('direct_connector_safe'):
            q=np.array(item['q'],dtype=float)
            if np.linalg.norm(q-q0)>1e-4: seeds.append(q)
    # Rank arm poses by fixed-finger clearance, not by jaw midpoint.
    def fk(q):
        d.qpos[w.qids[:5]]=q;d.qpos[w.qids[5]]=w.gripper;d.qvel[:]=0
        mujoco.mj_forward(m,d)
        fi=d.geom_xpos[fixed[2]].copy()
        mi=d.geom_xpos[moving[2]].copy()
        axis=(mi-fi)/max(1e-9,np.linalg.norm(mi-fi))
        return fi,axis
    rank=[]
    for s in seeds:
        fk(s);rank.append((min(signed_clearance(m,d,g,objid) for g in fixed),s.copy()))
    seeds=[s for _,s in sorted(rank,key=lambda x:x[0])[:8]]
    center=w.objp.copy(); R=w.objr.copy();half=m.geom_size[objid,:3].copy();radius=float(m.geom_size[fixed[2],0])
    stats=Counter();goals=[];attempts=0
    # Surface targets are expressed in the OBJECT coordinate frame.
    # 2 principal horizontal faces x 2 sides x 3 face heights x 2 clearances.
    for axisidx in (0,1):
      for side in (-1,1):
       normal=R[:,axisidx]*side
       desired_direction=-normal
       for zfrac in (-.45,0,.45):
        local=np.zeros(3);local[axisidx]=side*half[axisidx]
        local[2]=half[2]*zfrac
        surface=center+R@local
        for clearance in (.0015,.004):
         target=surface+normal*(radius+clearance)
         for seed_id,seed in enumerate(seeds):
          attempts+=1
          def residual(q):
              fp,jaw_axis=fk(q)
              axis_perp=jaw_axis-(jaw_axis@desired_direction)*desired_direction
              backward=max(0.,.02-(jaw_axis@desired_direction)*np.linalg.norm(d.geom_xpos[moving[2]]-fp))
              return np.r_[(fp-target),axis_perp*.012,[backward*.4],(q-seed)*.0015]
          try:
              fit=least_squares(residual,np.clip(seed,low+1e-6,high-1e-6),bounds=(low,high),max_nfev=45)
              q=np.asarray(fit.x)
          except (ValueError,FloatingPointError): stats['IK_EXCEPTION']+=1;continue
          fp,jaw_axis=fk(q)
          clearances=[signed_clearance(m,d,g,objid) for g in fixed]
          closest=min(clearances)
          alignment=float(jaw_axis@desired_direction)
          tip_err=float(np.linalg.norm(fp-target))
          if tip_err>.008 or alignment<.65:
              stats['GEOMETRY_NOT_ALIGNED']+=1;continue
          valid,why=w.check(q,True)
          if not valid:
              stats['ENDPOINT_'+str(why)]+=1;continue
          fk(q)
          if not w.segment_clear(q0,q,ds=.0125):
              stats['DIRECT_BLOCKED']+=1
              # Keep as a possible RRT goal; do not call it path-safe.
              direct=False
          else:
              stats['DIRECT_SAFE']+=1;direct=True
          item={'q':q.tolist(),'axis':axisidx,'side':side,'height_fraction':zfrac,
              'standoff_mm':clearance*1000,'tip_target_error_mm':round(tip_err*1000,4),
              'min_fixed_clearance_mm':round(closest*1000,4),
              'tip3_clearance_mm':round(clearances[2]*1000,4),
              'jaw_axis_cosine':round(alignment,5),'direct_connector_safe':direct,
              'seed_id':seed_id,'surface_target_xyz_m':target.tolist()}
          goals.append(item)
    # Whole-route RRT limited to promising terminal goals. Does not step physics.
    goals.sort(key=lambda x:(not x['direct_connector_safe'],abs(x['min_fixed_clearance_mm']-1.5),x['tip_target_error_mm']))
    selected=None;connector=None;search_attempts=0;rrt_fail=Counter()
    for item in goals[:10]:
        targetq=np.asarray(item['q'])
        if item['direct_connector_safe']:
            suffix=[q0.tolist(),targetq.tolist()];method='DIRECT'
        else:
            search_attempts+=1
            suffix,method=mod.rrt_connect(w,q0,targetq,np.random.default_rng(410140+ep+search_attempts),iterations=650)
            if suffix is None:rrt_fail[str(method)]+=1;continue
        full=original.tolist()+suffix[1:]
        try:
            safe=all(w.check(np.array(q)) for q in full)
            safe=safe and all(w.segment_clear(np.array(full[i-1]),np.array(full[i]),ds=.0125) for i in range(1,len(full)))
        except Exception:safe=False
        if not safe:stats['FULL_ROUTE_REVALIDATION_FAIL']+=1;continue
        selected=item;connector={'method':method,'path':full};break
    status='PRECONTACT_ROUTE_PASS' if connector else ('SAFE_PRECONTACT_GOAL_NO_ROUTE' if goals else 'NO_SAFE_FIXED_FINGER_TARGET')
    if connector:
        (OUT/f'EP{ep:02d}_PRECONTACT_ROUTE.json').write_text(json.dumps(connector['path'],indent=2))
    (OUT/f'EP{ep:02d}_PRECONTACT_GOALS.json').write_text(json.dumps(goals[:30],indent=2))
    return {'episode':ep,'status':status,'base_route_waypoints':len(original),'ik_attempts':attempts,
        'safe_fixed_finger_goals':len(goals),'direct_connector_goals':sum(x['direct_connector_safe'] for x in goals),
        'rrt_attempts':search_attempts,'rrt_failures':dict(rrt_fail),'candidate_counts':dict(stats),
        'selected_goal':selected,'final_route_waypoints':len(connector['path']) if connector else 0,
        'connector_method':connector['method'] if connector else None,
        'physics_stepped':False,'contact_entry_executed':False,'grasp_verified':False}

cases=[]
for ep in (0,18,37,56,74):
    print(f'========== B410.14 EP{ep:02d} ==========',flush=True)
    if ep in (0,18):
        try:case=run(ep)
        except Exception as e:case={'episode':ep,'status':'ERROR','error':type(e).__name__+': '+str(e),'grasp_verified':False}
    else:
        case={'episode':ep,'status':{37:'NO_ROUTE_FROZEN',56:'FROZEN_PHYSICAL_SUCCESS_UNMODIFIED',74:'PRECONTACT_UNSAFE_FROZEN'}[ep],
              'physics_stepped':False,'grasp_verified':False}
    cases.append(case);print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
for p in REQUIRED:assert sha(p)==hashes[str(p)],'IMMUTABLE_INPUT_CHANGED:'+str(p)
report=OUT/'B410_14_FINAL.json'
report.write_text(json.dumps({'stage':'B410.14','cases':cases,'input_sha256':hashes,
    'physics_steps':0,'grasp_lift_success':'NOT_TESTED','ep56_frozen':True,'real_robot_connection':False},indent=2,ensure_ascii=False))
print('========== B410.14 FINAL ==========',flush=True)
print('PRECONTACT_ROUTES_FOUND:',sum(c.get('status')=='PRECONTACT_ROUTE_PASS' for c in cases),'/2')
print('GRASP_LIFT_SUCCESS: NOT_TESTED')
print('EP56_FROZEN_REFERENCE_UNMODIFIED: YES')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',report)
