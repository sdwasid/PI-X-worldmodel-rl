#!/usr/bin/env python3
"""B410.8: offline, read-only, batch route and grasp-endpoint geometry audit.

Does not actuate, modify source/model, or infer physical grasp success.
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'Require ACTIVE_SCALE=0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'Unset HARDWARE_APPROVED'
import hashlib, importlib.util, json, math
from pathlib import Path
import numpy as np
import mujoco

ROOT=Path.cwd()
BASE=ROOT/'outputs/b409_mujoco'
OUT=BASE/'B410_8';OUT.mkdir(parents=True,exist_ok=True)
SRC=BASE/'B410_5/run.py'
REF=BASE/'B409_9/EP56/B409_9_EP56.json'
FROZEN=BASE/'B409_8/B409_8_EP56_YM2.py'
SCENE=BASE/'B409_4/scene_b409_bin1_physical.xml'
R7=BASE/'B410_7/B410_7_FINAL.json'
R00=BASE/'B410_7/EP00_GEOMETRIC_ROUTE.json'
R18=BASE/'B410_5/EP18_GEOMETRIC_ROUTE.json'
FILES=[SRC,REF,FROZEN,SCENE,R7,R00,R18]
for ep in (0,18,37,56,74):
    FILES.extend((BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz', BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'))
for f in FILES: assert f.is_file(), f'MISSING_REQUIRED_INPUT: {f}'
hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in FILES}
assert json.loads(REF.read_text()).get('b611_phase')=='COMPLETE','EP56_REFERENCE_NOT_COMPLETE'
spec=importlib.util.spec_from_file_location('b410_readonly',SRC)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
prior=json.loads(R7.read_text()); previous={int(c['episode']):c for c in prior['episodes']}

def inspect(ep, routefile=None):
    with np.load(BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz') as snap:
        w=mod.StaticPlanningWorld(snap,BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
    start_ok,start_reason=w.check(w.start,True)
    r={'episode':ep,'snapshot_step':90,'start_ok':bool(start_ok),'start_reason':start_reason,
       'prior_status':previous[ep]['status'],'trajectory_executed':False,'grasp_lift_verified':False}
    if routefile is None:
        r['status']='NO_ROUTE_AUDITED';return r
    route=np.asarray(json.loads(routefile.read_text()),dtype=float)
    assert route.ndim==2 and route.shape[1]==5 and len(route)>=2, 'INVALID_ROUTE_SHAPE'
    r['path_waypoints']=len(route)
    r['start_max_joint_difference_rad']=float(np.max(np.abs(route[0]-w.start)))
    if r['start_max_joint_difference_rad']>1e-5:
        r['status']='START_STATE_MISMATCH';return r
    waypoint_failures=[];segment_failures=[]
    for i,q in enumerate(route):
        ok,why=w.check(q,True)
        if not ok: waypoint_failures.append({'waypoint':i,'reason':why})
        if i and not w.segment_clear(route[i-1],q,ds=0.0125):
            segment_failures.append(i-1)
    r['waypoint_failures']=waypoint_failures
    r['segment_failures']=segment_failures
    r['route_static_clear']=(not waypoint_failures and not segment_failures)
    # Force endpoint FK after route checks (segment_clear leaves data at other poses).
    q=route[-1]
    w.d.qpos[w.qids[:5]]=q
    w.d.qpos[w.qids[5]]=w.gripper
    w.d.qvel[:]=0.0
    mujoco.mj_forward(w.m,w.d)
    fixed=w.d.geom_xpos[w.fid].copy()
    moving=w.d.geom_xpos[w.mid].copy()
    center=w.d.geom_xpos[w.object_id].copy()
    jaw=moving-fixed
    gap=np.linalg.norm(jaw)
    unit=jaw/max(gap,1e-12)
    offset=center-fixed
    longitudinal=float(np.dot(offset,unit))
    transverse=float(np.linalg.norm(offset-longitudinal*unit))
    objmat=w.d.geom_xmat[w.object_id].reshape(3,3)
    half_sizes=np.asarray(w.m.geom_size[w.object_id][:3],dtype=float)
    proj_half_extent=float(np.sum(np.abs(objmat.T@unit)*half_sizes))
    # Does the object's center project inside the interval joining the two jaw tips?
    center_between=bool(longitudinal>=0 and longitudinal<=gap)
    # Axis projection alone cannot prove pad contact; report only diagnostics.
    r['endpoint']={
        'fixed_tip_xyz_m':fixed.tolist(),
        'moving_tip_xyz_m':moving.tolist(),
        'object_center_xyz_m':center.tolist(),
        'jaw_tip_separation_mm':float(gap*1000),
        'object_center_projection_from_fixed_mm':float(longitudinal*1000),
        'object_center_perpendicular_to_jaw_axis_mm':float(transverse*1000),
        'object_projected_half_extent_mm':float(proj_half_extent*1000),
        'object_center_between_tip_projections':center_between,
        'fixed_tip_to_center_mm':float(np.linalg.norm(center-fixed)*1000),
        'moving_tip_to_center_mm':float(np.linalg.norm(center-moving)*1000),
    }
    r['status']='STATIC_ROUTE_PASS_ENDPOINT_UNVERIFIED' if r['route_static_clear'] else 'ROUTE_COLLISION_REGRESSION'
    return r

cases=[]
for ep in (0,18,37,56,74):
    route={0:R00,18:R18}.get(ep)
    try: case=inspect(ep,route)
    except Exception as e:
        case={'episode':ep,'status':'ERROR','error':str(e),'trajectory_executed':False,'grasp_lift_verified':False}
    cases.append(case)
    print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
for f in FILES:
    assert hashlib.sha256(f.read_bytes()).hexdigest()==hashes[str(f)],f'INPUT_MODIFIED: {f}'
report={'stage':'B410.8','scope':'OFFLINE_ROUTE_AND_ENDPOINT_GEOMETRY_AUDIT',
        'cases':cases,'input_sha256':hashes,'real_robot_connection':False,'torque_enable':False,
        'physical_success_not_tested':True}
result=OUT/'B410_8_FINAL.json';result.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('========== B410.8 FINAL ==========')
print('STATIC_ROUTES_CLEAR:',sum(x.get('route_static_clear',False) for x in cases),'/2')
print('EP56_FROZEN_REFERENCE_UNMODIFIED: YES')
print('GRASP_LIFT_SUCCESS: NOT_TESTED')
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE')
print('RESULT_JSON:',result)
