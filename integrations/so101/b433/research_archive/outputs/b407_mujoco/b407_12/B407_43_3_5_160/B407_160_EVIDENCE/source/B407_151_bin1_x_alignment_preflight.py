#!/usr/bin/env python3
"""B407.151: static micro-X correction from B407.149 frame559; no simulation steps."""
import os, json, hashlib
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must remain zero'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
ROOT=Path('outputs/b407_mujoco/b407_12')
OUT=ROOT/'B407_43_3_5_151'; OUT.mkdir(parents=True,exist_ok=True)
P=ROOT/'B407_43_3_5_149/b407_149_ORIGINAL.json'
G=ROOT/'B407_43_3_5_150/b407_150_bin1_placement_preflight.json'
assert P.is_file() and G.is_file(),f'MISSING_SOURCE: {P} or {G}'
run=json.loads(P.read_text()); geo=json.loads(G.read_text())
assert run['scene_hash']==geo['scene_hash'] and len(run['records'])==559
scene=Path(run['scene']).expanduser(); assert scene.is_file()
assert hashlib.sha256(scene.read_bytes()).hexdigest()==run['scene_hash']
m=mujoco.MjModel.from_xml_path(str(scene.resolve())); d=mujoco.MjData(m)
def jid(name):
    k=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name); assert k>=0,name; return int(k)
def gid(name):
    k=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name); assert k>=0,name; return int(k)
jn=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
jids=[jid(s) for s in jn]; qids=np.array([int(m.jnt_qposadr[j]) for j in jids])
fixed=gid('fixed_jaw_sph_tip3'); moving=gid('moving_jaw_sph_tip3'); obj=gid('b386_object_geom')
assert int(m.geom_type[obj])==int(mujoco.mjtGeom.mjGEOM_BOX)
body=int(m.geom_bodyid[obj]); fj=int(m.body_jntadr[body]); assert int(m.jnt_type[fj])==int(mujoco.mjtJoint.mjJNT_FREE)
oq=int(m.jnt_qposadr[fj]); r=run['records'][-1]
assert r['fixed_pad_contact'] and r['moving_pad_contact']
qstart=np.deg2rad(np.asarray(r['actual_deg'],float)); obj_pos=np.asarray(r['object_xyz'],float); obj_quat=np.asarray(r['object_quaternion'],float)
lo=np.array([m.jnt_range[j,0] for j in jids[:5]]); hi=np.array([m.jnt_range[j,1] for j in jids[:5]])
exc=float(np.degrees(np.max(np.abs(qstart[:5]-np.clip(qstart[:5],lo,hi)))))
assert exc<0.01, f'START_JOINT_EXCESS:{exc}'
qstart[:5]=np.clip(qstart[:5],lo,hi)
def forward(q, xyz, quat):
    d.qpos[:]=m.qpos0; d.qpos[qids[:5]]=q; d.qpos[qids[5]]=qstart[5]
    d.qpos[oq:oq+3]=xyz; d.qpos[oq+3:oq+7]=quat; d.qvel[:]=0
    mujoco.mj_forward(m,d)
def pad_pose():
    p=d.geom_xpos[fixed].copy(); R=Rotation.from_matrix(d.geom_xmat[fixed].reshape(3,3).copy())
    mid=(p+d.geom_xpos[moving])/2
    return p,R,mid
forward(qstart[:5],obj_pos,obj_quat)
p0,R0,mid0=pad_pose(); obj_R=Rotation.from_quat([obj_quat[1],obj_quat[2],obj_quat[3],obj_quat[0]])
local_pos=R0.inv().apply(obj_pos-p0); local_rot=R0.inv()*obj_R
bounds=geo['bin1_inner_bounds']; xmin,xmax,ymin,ymax=(float(bounds[k]) for k in ('xmin','xmax','ymin','ymax'))
assert xmin<xmax and ymin<ymax

def install(q):
    forward(q,obj_pos,obj_quat)
    p,R,mid=pad_pose(); op=p+R.apply(local_pos)
    qr=(R*local_rot).as_quat(); quat=np.array([qr[3],*qr[:3]])
    forward(q,op,quat)
    return pad_pose()[2],pad_pose()[1]
def inspect(q):
    mid,R=install(q)
    O=d.geom_xmat[obj].reshape(3,3).copy(); op=d.geom_xpos[obj].copy()
    half=np.abs(O)@m.geom_size[obj,:3]; omin=op-half; omax=op+half
    clearance={'left':(omin[0]-xmin)*1000,'right':(xmax-omax[0])*1000,'near':(omin[1]-ymin)*1000,'far':(ymax-omax[1])*1000}
    wall=env=nonpad=0.; worst=[]
    for i in range(d.ncon):
        c=d.contact[i]; pen=max(0.,-float(c.dist))*1000
        if pen<=1e-6: continue
        a=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom1)) or f'geom_{c.geom1}'
        b=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom2)) or f'geom_{c.geom2}'
        binhit=a.startswith('b386_visual_bin') or b.startswith('b386_visual_bin')
        ob='b386_object_geom' in (a,b)
        pad=ob and ((b if a=='b386_object_geom' else a) in ('fixed_jaw_sph_tip3','moving_jaw_sph_tip3'))
        if binhit: wall=max(wall,pen)
        elif ob and not pad: nonpad=max(nonpad,pen)
        elif not ob and not pad: env=max(env,pen)
        worst.append({'pair':[a,b],'pen_mm':round(pen,4)})
    return {'object_xyz':op.tolist(),'object_bottom_mm':float(omin[2]*1000),
            'clearance_mm':{k:round(v,4) for k,v in clearance.items()},
            'inside_xy':all(v>=0 for v in clearance.values()),
            'wall_mm':round(wall,5),'other_env_mm':round(env,5),'nonpad_object_mm':round(nonpad,5),
            'orientation_delta_deg':float(np.degrees((R0.inv()*R).magnitude())),
            'top_contacts':sorted(worst,key=lambda x:-x['pen_mm'])[:5]}

print('========== B407.151 START ==========',flush=True)
start=inspect(qstart[:5]); print('SCENE_HASH: PASS');print('START_CLEARANCES_MM:',start['clearance_mm']);print('START_BOTTOM_MM:',round(start['object_bottom_mm'],4))
assert abs(start['clearance_mm']['left']-(-1.1647))<0.15,'B150_START_GEOMETRY_MISMATCH'
# Search small +X reposition, preserving actual B149 gripper-object rigid pose.
results=[]; rng=np.random.default_rng(151)
for dx in (3.,5.,8.,12.):
    target=mid0+np.array([dx/1000,0,0]); choices=[]
    for weight in (10.,25.):
        for seed in [qstart[:5].copy(),np.clip(qstart[:5]+rng.normal(0,.03,5),lo+1e-8,hi-1e-8)]:
            def residual(q):
                forward(q,obj_pos,obj_quat); _,RR,mm=pad_pose()
                return np.r_[(mm-target)*1000,(R0.inv()*RR).as_rotvec()*weight,(q-qstart[:5])*.2]
            fit=least_squares(residual,np.clip(seed,lo+1e-8,hi-1e-8),bounds=(lo+1e-9,hi-1e-9),max_nfev=110)
            q=np.clip(fit.x,lo,hi); probe=inspect(q)
            mid,_=install(q); poserr=float(np.linalg.norm(mid-target)*1000)
            # All samples must remain above initial 128mm threshold; do not lower it.
            endpoint=bool(poserr<=3 and probe['orientation_delta_deg']<=10 and probe['object_bottom_mm']>=128
                          and probe['wall_mm']<=.1 and probe['other_env_mm']<=.1 and probe['inside_xy'])
            choices.append({'dx_mm':dx,'q5_rad':q.tolist(),'position_error_mm':round(poserr,4),'endpoint_pass':endpoint,**probe})
    best=min(choices,key=lambda c:(not c['endpoint_pass'],max(0,-min(c['clearance_mm'].values()))*5+c['position_error_mm']+c['orientation_delta_deg']*.2))
    segments=[]; qend=np.asarray(best['q5_rad']); first_fail=None
    for i in range(61):
        t=i/60; u=t**3*(10-15*t+6*t*t)
        state=inspect(qstart[:5]*(1-u)+qend*u)
        segments.append(state)
        if first_fail is None and (state['wall_mm']>.1 or state['other_env_mm']>.1 or state['object_bottom_mm']<128): first_fail={'sample':i,**state}
    best['path_max_wall_mm']=max(s['wall_mm'] for s in segments)
    best['path_max_other_env_mm']=max(s['other_env_mm'] for s in segments)
    best['path_min_bottom_mm']=min(s['object_bottom_mm'] for s in segments)
    best['path_max_ori_delta_deg']=max(s['orientation_delta_deg'] for s in segments)
    best['path_first_failure']=first_fail
    best['sampled_path_pass']=bool(first_fail is None and best['endpoint_pass'] and best['path_max_ori_delta_deg']<=10)
    results.append(best)
    print('DX_MM:',dx,'END_PASS:',best['endpoint_pass'],'PATH_PASS:',best['sampled_path_pass'],
          'POS_ERR_MM:',best['position_error_mm'],'ORI_DELTA_DEG:',round(best['orientation_delta_deg'],3),
          'LEFT_MM:',best['clearance_mm']['left'],'MIN_BOTTOM_MM:',round(best['path_min_bottom_mm'],3),
          'MAX_WALL_MM:',best['path_max_wall_mm'],'MAX_ENV_MM:',best['path_max_other_env_mm'],flush=True)
passing=[r for r in results if r['sampled_path_pass']]
preferred=max(passing,key=lambda c:min(c['clearance_mm'].values())) if passing else None
report={'stage':'B407.151','scene_hash':run['scene_hash'],'start':start,'candidates':results,
        'passing_dx_mm':[x['dx_mm'] for x in passing], 'recommended':preferred,
        'target_bin_confirmed':False,'dynamic_verified':False,'continuous_path_certified':False,
        'release_verified':False,'physics_step':False,'real_robot_connection':False,'torque_enable':False,'active_scale':0.0}
dest=OUT/'b407_151_x_alignment_preflight.json';dest.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('========== B407.151 FINAL ==========',flush=True)
print('STATIC_PATH_PASS_DX_MM:',report['passing_dx_mm'],flush=True)
print('RECOMMENDED_DX_MM:',preferred['dx_mm'] if preferred else None,flush=True)
print('DYNAMIC_VERIFIED: NO\nRELEASE_VERIFIED: NO\nPHYSICS_STEP: FALSE\nREAL_ROBOT_CONNECTION: NO\nTORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',dest,'\nB407.151 COMPLETE',flush=True)
