"""Simulation-only reset-state reconstruction, not trajectory replay."""
import os, json, hashlib, zipfile, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import mujoco
assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_03_1_1_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.03.1.1',status='BLOCKED',hardware=False,training=False,physics_steps=0,episodes=[],scope='synthetic upright object reset preserving STEP90 XY and projected yaw; sampled parking poses; no historical action replay, grasp or placement')
protected={}; eps=(0,18,37,56,74)
NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
def protect(p,digest=None):
    h=sha(p)
    if digest is not None: assert h==digest, f'HASH_MISMATCH: {p}'
    protected[p]=h
    return p

def locate(name,digest):
    candidates=[Path.home()/name,Path.home()/'Downloads'/name]
    for folder in (Path.home(),Path.home()/'Downloads'):
        candidates.extend(sorted(folder.glob(Path(name).stem+'*.zip')))
    for p in dict.fromkeys(candidates):
        if p.is_file() and sha(p)==digest: return protect(p,digest)
    raise RuntimeError('MISSING_VERIFIED_ARCHIVE: '+name)

def idx(m,typ,name):
    i=mujoco.mj_name2id(m,typ,name); assert i>=0,name; return int(i)
def sat_gap(m,d,a,b):
    A=d.geom_xmat[a].reshape(3,3); C=d.geom_xmat[b].reshape(3,3); p=d.geom_xpos[b]-d.geom_xpos[a]; gaps=[]
    for x in [*A.T,*C.T]+[np.cross(y,z) for y in A.T for z in C.T]:
        norm=np.linalg.norm(x)
        if norm>1e-10:
            x=x/norm; gaps.append(abs(p@x)-m.geom_size[a,:3]@np.abs(A.T@x)-m.geom_size[b,:3]@np.abs(C.T@x))
    return float(max(gaps))
try:
    f=protect(Path.home()/'B421_07_FINAL_EVIDENCE.zip')
    with zipfile.ZipFile(f) as z:
        manifest=json.loads(z.read('MANIFEST.json'))
        for r in manifest:
            assert hashlib.sha256(z.read(r['archive'])).hexdigest()==r['sha256']
            if r['archive'].startswith('experiments/'): protect(B/r['archive'].removeprefix('experiments/'),r['sha256'])
    assert len(manifest)==56; S['verified_b421_files']=len(manifest)
    protect(B/'B422_09/B422_09_FINAL_EVIDENCE.zip','99e2af1a07fddd1e302ff5526239d599240fd7b20a7c99480807456b29893892')
    right=locate('B423_02_4_3_RESULTS.zip','63125cf92dad07d3dd5068d6316e989b6cf8456d931d6007151d9e5d6be135ae')
    with zipfile.ZipFile(right) as z: assert z.testzip() is None
    S['right_success_archive_verified']=True
    prior=locate('B423_03_1_RESULTS.zip','ad2bf845ffef9a25a9b3588f9d7c23e9b80da3118e8ca043eb4487b0fcc82de6')
    # Load only immutable original snapshots. Missing episode files are reported independently.
    inputs={}; poses={}
    for ep in eps:
        try:
            p=protect(B/'B410_1'/f'EP{ep:02d}_STEP90.npz'); model=protect(B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
            with np.load(p,allow_pickle=False) as n: snap={k:n[k].copy() for k in n.files}
            assert int(snap['episode'])==ep and int(snap['step'])==90
            m=mujoco.MjModel.from_binary_path(str(model)); j=[idx(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES]; q=[int(m.jnt_qposadr[k]) for k in j]
            assert np.isfinite(snap['qpos']).all() and snap['qpos'].shape==(m.nq,)
            poses[ep]=snap['qpos'][q].copy(); inputs[ep]=(p,model,snap)
            del m
        except Exception as e: S['episodes'].append(dict(ep=ep,status='INPUT_BLOCKED',error=repr(e)))
    for ep,(p,model,snap) in inputs.items():
      report=dict(ep=ep,status='NO_VALID_RESET',attempts=[],source_snapshot=str(p),source_model=str(model)); S['episodes'].append(report)
      try:
        m=mujoco.MjModel.from_binary_path(str(model)); d=mujoco.MjData(m)
        j=[idx(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES]; q=np.array([m.jnt_qposadr[k] for k in j]); v=np.array([m.jnt_dofadr[k] for k in j]); a=np.array([idx(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in NAMES]); assert all(m.jnt_limited[j])
        lo=m.jnt_range[j,0].copy(); hi=m.jnt_range[j,1].copy()
        for i,k in enumerate(a):
            if m.actuator_ctrllimited[k]: lo[i]=max(lo[i],m.actuator_ctrlrange[k,0]); hi[i]=min(hi[i],m.actuator_ctrlrange[k,1])
        obj=idx(m,mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom'); body=int(m.geom_bodyid[obj]); assert m.geom_type[obj]==mujoco.mjtGeom.mjGEOM_BOX
        name=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g)
        d.qpos[:]=snap['qpos']; mujoco.mj_forward(m,d); center=d.geom_xpos[obj].copy(); tilt0=float(np.degrees(np.arccos(np.clip(d.geom_xmat[obj].reshape(3,3)[2,2],-1,1))))
        report.update(original_center_m=center.tolist(),original_tilt_deg=tilt0)
        # Explicit synthetic reset: retain horizontal center, project yaw, set bottom on support.
        from scipy.spatial.transform import Rotation
        R0=d.geom_xmat[obj].reshape(3,3).copy()
        yaw=float(np.arctan2(R0[1,0],R0[0,0]))
        R=Rotation.from_euler('z',yaw).as_matrix()
        supports=[]
        for g in range(m.ngeom):
            if m.geom_bodyid[g]!=0 or m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX: continue
            if not any(t in name(g).lower() for t in ('floor','table')): continue
            if not ((int(m.geom_contype[g])&int(m.geom_conaffinity[obj])) or (int(m.geom_contype[obj])&int(m.geom_conaffinity[g]))): continue
            G=d.geom_xmat[g].reshape(3,3)
            if not np.allclose(G[:,2],[0,0,1],atol=1e-6): continue
            local=G.T@(center-d.geom_xpos[g]); ext=np.abs(G.T@R)@m.geom_size[obj,:3]
            if np.all(np.abs(local[:2])+ext[:2]<=m.geom_size[g,:2]):
                top=float(d.geom_xpos[g,2]+m.geom_size[g,2]); supports.append((top,g))
        if not supports: report['status']='NO_SUPPORT_FOOTPRINT'; continue
        top,g=max(supports)
        center[2]=top+float(m.geom_size[obj,2])+.0001
        free=[k for k in range(m.njnt) if m.jnt_bodyid[k]==body and m.jnt_type[k]==mujoco.mjtJoint.mjJNT_FREE]
        assert len(free)==1,'OBJECT_FREE_JOINT'
        adr=int(m.jnt_qposadr[free[0]])
        body_R=R@d.geom_xmat[obj].reshape(3,3).T@d.xmat[body].reshape(3,3)
        quat=Rotation.from_matrix(body_R).as_quat()
        reset_q=snap['qpos'].copy()
        reset_q[adr:adr+3]=center-body_R@m.geom_pos[obj]
        reset_q[adr+3:adr+7]=quat[[3,0,1,2]]
        report.update(synthetic_object_reset=True,reset_center_m=center.tolist(),support_geom=name(g),projected_yaw_rad=yaw)
        pairs=[]
        for x in range(m.ngeom):
          for y in range(x+1,m.ngeom):
            bx,by=int(m.geom_bodyid[x]),int(m.geom_bodyid[y]); enabled=(int(m.geom_contype[x])&int(m.geom_conaffinity[y])) or (int(m.geom_contype[y])&int(m.geom_conaffinity[x]))
            if bx==by or not enabled: continue
            if (bx==body and by!=0) or (by==body and bx!=0) or ((bx==0)!=(by==0) and body not in (bx,by)): pairs.append((x,y))
        def evaluate():
            bad=[]; supports=[]; fsum=0.; gap=.05; closest=None
            for c_i in range(d.ncon):
                c=d.contact[c_i]; x,y=int(c.geom1),int(c.geom2); bx,by=int(m.geom_bodyid[x]),int(m.geom_bodyid[y]); pair=[name(x),name(y)]
                if bx==by: continue
                if body in (bx,by) and 0 in (bx,by):
                    other=y if bx==body else x; n=name(other).lower(); normal=np.asarray(c.frame[:3])*(1 if bx==0 else -1)
                    if ('floor' in n or 'table' in n) and normal[2]>=.9 and c.dist>=-.001:
                        f=np.zeros(6); mujoco.mj_contactForce(m,d,c_i,f); fsum+=max(0.,float(f[0])); supports.append(name(other)); continue
                bad.append(pair)
            for x,y in pairs:
                g=float(mujoco.mj_geomDistance(m,d,x,y,.05,None))
                if abs(g)<=1e-10 and all(m.geom_type[k]==mujoco.mjtGeom.mjGEOM_BOX for k in (x,y)):
                    s=sat_gap(m,d,x,y)
                    if s>1e-6: g=min(.05,s-1e-6)
                if not np.isfinite(g): g=-np.inf
                if g<gap: gap=g; closest=[name(x),name(y)]
            tilt=float(np.degrees(np.arccos(np.clip(d.geom_xmat[obj].reshape(3,3)[2,2],-1,1))))
            drift=float(np.linalg.norm(d.geom_xpos[obj]-center)*1000)
            vel=np.zeros(6); mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,body,vel,0)
            finite=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.ctrl).all() and np.isfinite([gap,tilt,drift,fsum]).all())
            safe=finite and not bad and gap>=.001 and tilt<=5 and drift<=2 and np.all(d.qpos[q]>=lo-.003) and np.all(d.qpos[q]<=hi+.003)
            settled=safe and bool(supports) and fsum>0 and np.max(np.abs(d.qvel[v]))<=.03 and np.linalg.norm(vel[3:])<=.002 and np.linalg.norm(vel[:3])<=.03 and np.max(np.abs(d.qpos[q]-d.ctrl[a]))<=.004
            return dict(safe=bool(safe),settled=bool(settled),clearance_mm=gap*1000,closest_pair=closest,forbidden=bad,supports=supports,support_force_N=fsum,tilt_deg=tilt,drift_mm=drift,object_speed_m_s=float(np.linalg.norm(vel[3:])),arm_speed_rad_s=float(np.max(np.abs(d.qvel[v]))))
        # Static screening only: no trajectory or real robot command is generated.
        rng=np.random.default_rng(4230311+ep)
        candidates=[(f'historical_{k}',poses[k].copy()) for k in [ep]+[k for k in poses if k!=ep]]
        candidates += [('model_qpos0',m.qpos0[q].copy()),('range_midpoint',(lo+hi)/2)]
        for k in range(512):
            candidates.append((f'joint_sample_{k}',rng.uniform(lo+.02*(hi-lo),hi-.02*(hi-lo))))
        static_passes=0
        for src,target in candidates:
            target=target.copy(); r=dict(arm_pose_source_ep=src,synthetic_reset=True,trace=[]); report['attempts'].append(r)
            if not np.isfinite(target).all() or np.any(target<lo) or np.any(target>hi): r['reason']='TARGET_RANGE'; continue
            mujoco.mj_resetData(m,d); d.qpos[:]=reset_q; d.qpos[q]=target; d.qvel[:]=0; d.ctrl[a]=target; mujoco.mj_forward(m,d)
            assert np.linalg.norm(d.geom_xpos[obj]-center)<1e-7,'RESET_CENTER_MISMATCH'
            met=evaluate(); r['initial']=met
            if not met['safe']: r['reason']='STATIC_UNSAFE'; continue
            static_passes+=1
            if static_passes>5: r['reason']='DYNAMIC_BUDGET'; break
            streak=0
            for k in range(400):
                mujoco.mj_step(m,d); S['physics_steps']+=1; mujoco.mj_forward(m,d); met=evaluate(); r['trace'].append(met)
                if not met['safe']: r['reason']='DYNAMIC_UNSAFE'; break
                streak=streak+1 if met['settled'] else 0
                if streak>=40:
                    state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION)); mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
                    fn=OUT/f'EP{ep:02d}_REBUILT_STATE.npz'; np.savez_compressed(fn,episode=ep,qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),integration_state=state,object_xyz=d.geom_xpos[obj].copy(),object_rotation=d.geom_xmat[obj].copy(),arm_pose_source_ep=src,model_sha256=protected[model])
                    check=mujoco.MjData(m); mujoco.mj_setState(m,check,state,mujoco.mjtState.mjSTATE_INTEGRATION); mujoco.mj_forward(m,check); assert np.array_equal(check.qpos,d.qpos)
                    r['reason']='PASS'; report.update(status='RESET_PASS',state_file=fn.name,state_sha256=sha(fn),settled_streak=streak,final=met,arm_pose_source_ep=src); break
            else: r['reason']='SETTLE_TIMEOUT'
            if report['status']=='RESET_PASS': break
        print('EP',ep,report['status'],flush=True)
      except Exception as e: report.update(status='CASE_BLOCKED',error=repr(e),traceback=traceback.format_exc())
    S['pass_count']=sum(r['status']=='RESET_PASS' for r in S['episodes']); S['status']='RESET_BATCH_PASS' if S['pass_count']==5 else 'RESET_BATCH_INCOMPLETE'
except Exception as e: S.update(error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items()); (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2)); (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_03_1_1_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir(): z.write(p,p.name)
    print('STATUS:',S['status'],'PASS_COUNT:',S.get('pass_count',0),'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
