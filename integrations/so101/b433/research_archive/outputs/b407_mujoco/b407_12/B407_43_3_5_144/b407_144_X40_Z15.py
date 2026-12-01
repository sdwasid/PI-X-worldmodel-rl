#!/usr/bin/env python3
"""B407.143: robot+object horizontal transport STATIC waypoint preflight only."""
import os, json, hashlib
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

assert os.getenv('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.getenv('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
ROOT=Path('outputs/b407_mujoco/b407_12')
OUT=ROOT/'B407_43_3_5_144/X40_Z15'; OUT.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'B407_43_3_5_87/b407_87_original_collision_dynamic.json'
DYN=ROOT/'B407_43_3_5_142/b407_142_MARGIN.json'
SUMMARY=ROOT/'B407_43_3_5_142/b407_142_summary.json'
GEO=ROOT/'B407_43_3_5_133/b407_133_transport_preflight.json'
for p in [BASE,DYN,SUMMARY,GEO]: assert p.is_file(),f'MISSING: {p}'
base=json.loads(BASE.read_text()); run=json.loads(DYN.read_text()); summary=json.loads(SUMMARY.read_text()); geo=json.loads(GEO.read_text())
expected=base['scene_hash']; assert run['scene_hash']==summary['scene_hash']==geo['scene_hash']==expected
scene=Path(base['scene']).expanduser(); assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected
assert geo['start_bin_by_nearest_center'].lower()=='bin2' and geo['other_bin'].lower()=='bin1'
rows=run['records']; assert len(rows)==359
r=rows[-1]; assert r['fixed_pad_contact'] and r['moving_pad_contact']
m=mujoco.MjModel.from_xml_path(str(scene.resolve())); d=mujoco.MjData(m)
jn=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
def objid(t,n):
    i=int(mujoco.mj_name2id(m,t,n)); assert i>=0,n; return i
jids=[objid(mujoco.mjtObj.mjOBJ_JOINT,n) for n in jn]; qids=np.array([int(m.jnt_qposadr[j]) for j in jids])
gfix=objid(mujoco.mjtObj.mjOBJ_GEOM,'fixed_jaw_sph_tip3')
gmove=objid(mujoco.mjtObj.mjOBJ_GEOM,'moving_jaw_sph_tip3')
gobj=objid(mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom')
bid=int(m.geom_bodyid[gobj]); fj=int(m.body_jntadr[bid]); assert int(m.jnt_type[fj])==int(mujoco.mjtJoint.mjJNT_FREE)
oq=int(m.jnt_qposadr[fj])
qstart=np.deg2rad(np.asarray(r['actual_deg'],dtype=float)); obj_xyz=np.asarray(r['object_xyz'],dtype=float)
obj_quat=np.asarray(r['object_quaternion'],dtype=float); assert qstart.shape==(6,) and obj_quat.shape==(4,)
lo=np.array([float(m.jnt_range[j,0]) for j in jids[:5]]); hi=np.array([float(m.jnt_range[j,1]) for j in jids[:5]])
excess=np.max(np.rad2deg(np.abs(qstart[:5]-np.clip(qstart[:5],lo,hi))))
assert excess<=0.01,f'START_JOINT_OUT_OF_RANGE:{excess}'
qstart[:5]=np.clip(qstart[:5],lo,hi)

def forward(q5, op, oq4):
    d.qpos[:]=m.qpos0; d.qpos[qids[:5]]=q5; d.qpos[qids[5]]=qstart[5]
    d.qpos[oq:oq+3]=op; d.qpos[oq+3:oq+7]=oq4; d.qvel[:]=0
    mujoco.mj_forward(m,d)
def fixed_pose():
    pos=d.geom_xpos[gfix].copy(); rot=Rotation.from_matrix(d.geom_xmat[gfix].reshape(3,3).copy())
    midpoint=(pos+d.geom_xpos[gmove])/2
    return pos,rot,midpoint
forward(qstart[:5],obj_xyz,obj_quat)
fp0,fr0,mid0=fixed_pose()
objrot0=Rotation.from_quat([obj_quat[1],obj_quat[2],obj_quat[3],obj_quat[0]])
local_pos=fr0.inv().apply(obj_xyz-fp0); local_rot=fr0.inv()*objrot0

def install(q5):
    forward(q5,obj_xyz,obj_quat)
    fp,fr,mid=fixed_pose()
    op=fp+fr.apply(local_pos); qr=(fr*local_rot).as_quat(); oq4=[qr[3],qr[0],qr[1],qr[2]]
    forward(q5,op,oq4)
    return mid,fr

def collisions():
    wall=0.; other_environment=0.; nonpad=0.; max_other=0.; pairs=[]
    for i in range(d.ncon):
        c=d.contact[i]; pen=max(0.,-float(c.dist))*1000
        if pen<1e-6: continue
        a=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom1)) or f'geom_{c.geom1}'
        b=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom2)) or f'geom_{c.geom2}'
        binhit=a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin')
        ob=('b386_object_geom' in (a,b))
        other=b if a=='b386_object_geom' else a
        allowed_pad=ob and other in ('fixed_jaw_sph_tip3','moving_jaw_sph_tip3')
        # Object against jaw may be part of the grasp, but is reported separately.
        if binhit: wall=max(wall,pen)
        elif ob and not allowed_pad: nonpad=max(nonpad,pen)
        elif not allowed_pad: max_other=max(max_other,pen)
        if not allowed_pad and not binhit and not ob: other_environment=max(other_environment,pen)
        pairs.append({'geom':[a,b],'penetration_mm':round(pen,5),'bin':binhit,'object':ob,'target_pad':allowed_pad})
    return {'wall_mm':round(wall,5),'other_environment_mm':round(other_environment,5),
            'nonpad_object_mm':round(nonpad,5),'other_mm':round(max_other,5),
            'worst_pairs':sorted(pairs,key=lambda x:-x['penetration_mm'])[:5]}

def geom_bottom():
    mat=d.geom_xmat[gobj].reshape(3,3)
    assert int(m.geom_type[gobj])==int(mujoco.mjtGeom.mjGEOM_BOX)
    return float((d.geom_xpos[gobj,2]-(np.abs(mat)@m.geom_size[gobj,:3])[2])*1000)

initbottom=geom_bottom(); assert initbottom>=130, f'B142_BOTTOM_BELOW_130:{initbottom}'
# First confirm local direction against the bins; BIN1 is the other bin, not yet the user-confirmed target.
ytarget=float(geo['bins']['bin1'][0]['center'][1]) if isinstance(geo.get('bins',{}).get('bin1'),list) else 0.
# Use bin floors to avoid first-item ordering assumptions.
def bin_floor(n):
    for item in geo['bins'][n]:
        if item['name'].endswith('_floor'): return np.array(item['center'],float)
    raise RuntimeError('BIN_FLOOR_MISSING:'+n)
c1=bin_floor('bin1'); c2=bin_floor('bin2'); assert c1[1]<c2[1]
# Flat horizontal move at the current height: five route checkpoints.
dy=float(c1[1]-obj_xyz[1]); fractions=[0.0,0.25,0.5,0.75,1.0]
# Keep current X: a target-bin center alignment is a later planning choice, not an automatic assumption.
dx_mm=40.0
dz_mm=15.0
rng=np.random.default_rng(143); current=qstart[:5].copy(); outcomes=[]
print('========== B407.143 HORIZONTAL STATIC PREFLIGHT ==========',flush=True)
print('SCENE_HASH: PASS',flush=True)
print('START_OBJECT_XYZ:',obj_xyz.round(6).tolist(), 'START_BOTTOM_MM:',round(initbottom,4),flush=True)
print('BIN2_CENTER:',c2.round(6).tolist(),'BIN1_CENTER:',c1.round(6).tolist(),flush=True)
print('CANDIDATE_DY_MM:',round(dy*1000,3),'TARGET_BIN_CONFIRMED: NO',flush=True)
print('START_JOINT_EXCESS_DEG:',round(float(excess),7),flush=True)
for fraction in fractions:
    target=mid0+np.array([dx_mm*fraction/1000.,dy*fraction,dz_mm*fraction/1000.])
    candidates=[]
    for weight in (8.,20.):
        for seed in [current.copy(),qstart[:5].copy(),*[np.clip(current+rng.normal(0,.12,5),lo+1e-8,hi-1e-8) for _ in range(2)]]:
            seed=np.clip(seed,lo+1e-8,hi-1e-8)
            def fun(q):
                forward(q,obj_xyz,obj_quat)
                _,fr,mid=fixed_pose()
                return np.r_[(mid-target)*1000,(fr0.inv()*fr).as_rotvec()*weight,(q-current)*0.8]
            sol=least_squares(fun,seed,bounds=(lo+1e-9,hi-1e-9),max_nfev=110)
            q=np.clip(sol.x,lo,hi); mid,fr=install(q)
            p=float(np.linalg.norm(mid-target)*1000)
            orient=float(np.degrees((fr0.inv()*fr).magnitude()))
            col=collisions(); bottom=geom_bottom()
            # Previous dynamic grasp at frame359 is the reference pose; do not waive the >10deg rule.
            endpoint_ok=p<=3 and orient<=10 and col['wall_mm']<=.1 and col['other_environment_mm']<=.1 and bottom>=128
            candidates.append({'q5_rad':q.tolist(),'q5_deg':np.rad2deg(q).round(5).tolist(),
                'pos_err_mm':round(p,4),'orientation_err_deg':round(orient,4),
                'bottom_mm':round(bottom,4),'collision':col,'endpoint_pass':bool(endpoint_ok)})
    best=min(candidates,key=lambda x:(not x['endpoint_pass'],x['pos_err_mm']+.3*x['orientation_err_deg']+10*x['collision']['wall_mm']+2*max(0.,128-x['bottom_mm'])))
    best['fraction']=fraction; best['object_target_y_m']=float(obj_xyz[1]+dy*fraction)
    outcomes.append(best)
    print('FRACTION:',fraction,'TARGET_Y_M:',round(best['object_target_y_m'],5),
          'POS_MM:',best['pos_err_mm'],'ORI_DEG:',best['orientation_err_deg'],
          'BOTTOM_MM:',best['bottom_mm'],'WALL_MM:',best['collision']['wall_mm'],
          'OTHER_ENV_MM:',best['collision']['other_environment_mm'],
          'PASS:',best['endpoint_pass'],flush=True)
    if best['endpoint_pass']: current=np.array(best['q5_rad'])

# Check only joint interpolation between consecutive accepted waypoints; no physics steps.
segments=[]; previous_q=qstart[:5].copy()
for best in outcomes[1:]:
    if not best['endpoint_pass']:
        segments.append({'to_fraction':best['fraction'],'checked':False,'reason':'ENDPOINT_FAIL'}); break
    qnext=np.array(best['q5_rad']); worstbin=0.; worstenv=0.; minbottom=1e9
    for i in range(41):
        t=i/40; u=t*t*t*(10-15*t+6*t*t)
        install((1-u)*previous_q+u*qnext)
        col=collisions(); worstbin=max(worstbin,col['wall_mm']); worstenv=max(worstenv,col['other_environment_mm']); minbottom=min(minbottom,geom_bottom())
    segments.append({'to_fraction':best['fraction'],'checked':True,'samples':41,
                     'max_bin_mm':round(worstbin,5),'max_other_environment_mm':round(worstenv,5),
                     'min_object_bottom_mm':round(minbottom,5),
                     'sampled_segment_pass':bool(worstbin<=.1 and worstenv<=.1 and minbottom>=128)})
    previous_q=qnext
report={'stage':'B407.143','scene_hash':expected,'reference':'B407.142 dynamic frame359',
        'start_object_xyz':obj_xyz.tolist(),'start_bottom_mm':initbottom,'bin1_center':c1.tolist(),'bin2_center':c2.tolist(),
        'outcomes':outcomes,'segments':segments,'target_bin_confirmed':False,
        'full_collision_certified':False,'continuous_path_verified':False,'dynamics_verified':False,
        'physics_step':False,'real_robot_connection':False,'torque_enable':False,'active_scale':0.0}
dst=OUT/'b407_143_horizontal_preflight.json'; dst.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('========== B407.143 FINAL ==========',flush=True)
print('ENDPOINTS_PASS:',sum(x['endpoint_pass'] for x in outcomes),'/',len(outcomes),flush=True)
print('SEGMENTS_CHECKED:',sum(x['checked'] for x in segments),'/',4,flush=True)
print('ALL_CHECKED_SEGMENTS_PASS:',all(x.get('sampled_segment_pass',False) for x in segments) if segments else False,flush=True)
print('ENDPOINT_TARGET_BIN_CONFIRMED: NO',flush=True)
print('FULL_COLLISION_CERTIFIED: NO',flush=True)
print('DYNAMIC_TRANSPORT: NOT_VERIFIED',flush=True)
print('PHYSICS_STEP: FALSE',flush=True)
print('REAL_ROBOT_CONNECTION: NO',flush=True)
print('TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',dst,flush=True)
print('B407.143 COMPLETE',flush=True)
