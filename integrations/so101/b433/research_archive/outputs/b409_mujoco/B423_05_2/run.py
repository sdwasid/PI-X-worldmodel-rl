"""B423.05.2: disposable six-step dynamics probes of saved policy candidates."""
import os, hashlib, zipfile, json, io, types, traceback, tempfile
from pathlib import Path
import numpy as np
import mujoco
assert os.getenv('ACTIVE_SCALE')=='0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'
O=Path(tempfile.mkdtemp(prefix='B423_05_2_',dir=B))
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
def archive(stem,digest):
    for folder in (Path.home(),Path.home()/'Downloads',B/'B422_09'):
        for p in folder.glob(stem+'*.zip'):
            if sha(p)==digest:
                protected[p]=digest
                return p
    raise RuntimeError('MISSING_OR_HASH_MISMATCH '+stem)
S=dict(stage='B423.05.2',status='BLOCKED',hardware=False,training=False,active_scale=0.,preview_steps=0,committed_steps=0,results=[])
try:
    p=archive('B421_07_FINAL_EVIDENCE','1e991d17ae5e549c39833188c72ddec745c8f784a92e3ec54eb288d65741574f')
    with zipfile.ZipFile(p) as z:
        rows=json.loads(z.read('MANIFEST.json')); assert len(rows)==56
        for r in rows:
            b=z.read(r['archive']); assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
    S['verified_b421_files']=56
    archive('B422_09_FINAL_EVIDENCE','99e2af1a07fddd1e302ff5526239d599240fd7b20a7c99480807456b29893892')
    archive('B423_02_4_3_RESULTS','63125cf92dad07d3dd5068d6316e989b6cf8456d931d6007151d9e5d6be135ae')
    archive('B423_04_2_RESULTS','8c217fd757ce3d702e4b014f70ff75d1ced321c2780c0dad8e930b35b6ca3b03')
    prior=archive('B423_05_1_RESULTS','6a4244d658c28a2dc3a7819c872afcd1b3bb47c023261bbe3c4a2e1a6e7d8b99')
    lift=archive('B423_03_3_4_RESULTS','2ba5c4415fb7fe0545c5cf3b4084b82680f4aace3cc7a30c1147b6773a208902')
    p=B/'B410_23/run.py'; protected[p]=sha(p); source=p.read_text(); anchor='\npaths=list(v.FROZEN)'; assert source.count(anchor)==1
    prev=types.ModuleType('b423_static'); exec(compile(source.split(anchor)[0],str(p),'exec'),prev.__dict__)
    with zipfile.ZipFile(prior) as z: report=json.loads(z.read('SUMMARY.json'))
    assert report['status']=='CANDIDATE_INTERFACE_PASS' and report['frozen_unchanged']
    for row in report['results']:
        ep=row['ep']; assert ep in (18,37,56,74) and row['pass_']
        with zipfile.ZipFile(lift) as z:
            snap=O/f'EP{ep:02d}_REBUILT_STATE.npz'; snap.write_bytes(z.read(snap.name))
            with np.load(io.BytesIO(z.read(f'EP{ep}_C1_V0_LIFT_STATE.npz')),allow_pickle=False) as n:
                saved=n['integration_state'].copy(); model_hash=str(n['model_sha256'].item()); saved_ctrl=n['ctrl'].copy(); saved_q=n['qpos'].copy()
        model=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'; assert sha(model)==model_hash; protected[model]=model_hash
        w=prev.world(ep,snap); m=w.m; initial=w.d; obj=w.object_id; qids=np.array(w.qids); aids=np.array(w.aids)
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_setState(m,initial,saved,spec); mujoco.mj_forward(m,initial)
        assert np.array_equal(initial.ctrl,saved_ctrl) and np.array_equal(initial.qpos,saved_q)
        lo=np.array([m.jnt_range[j,0] for j in w.jids]); hi=np.array([m.jnt_range[j,1] for j in w.jids])
        for i,a in enumerate(aids):
            if m.actuator_ctrllimited[a]: lo[i]=max(lo[i],m.actuator_ctrlrange[a,0]); hi[i]=min(hi[i],m.actuator_ctrlrange[a,1])
        fixed={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)}
        moving={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)}
        w.pairs=[(a,b) for a,b in w.pairs if not ((a==obj and b in fixed|moving) or (b==obj and a in fixed|moving))]
        def metrics(d):
            forces=[0.,0.]; normals=[[],[]]; forbidden=[]; support=False
            for i in range(d.ncon):
                c=d.contact[i]; a,b=int(c.geom1),int(c.geom2); x,y=int(m.geom_bodyid[a]),int(m.geom_bodyid[b]); f=np.zeros(6); mujoco.mj_contactForce(m,d,i,f)
                if w.object_body in (x,y):
                    other=b if x==w.object_body else a; body=int(m.geom_bodyid[other])
                    if body==0:
                        name=w.name(other).lower()
                        if 'floor' in name or 'table' in name: support=True
                        else: forbidden.append([w.name(a),w.name(b)])
                        continue
                    if body==w.object_body: continue
                    k=0 if other in fixed else 1 if other in moving else -1
                    if k<0: forbidden.append([w.name(a),w.name(b)]); continue
                    forces[k]+=max(0.,float(f[0])); normals[k].append(np.array(c.frame[:3])*(1 if x==w.object_body else -1))
                elif x!=y and (min(a,b),max(a,b)) not in w.baseline_pairs: forbidden.append([w.name(a),w.name(b)])
            opposing=any(a@b<=-.8 for a in normals[0] for b in normals[1]); return forces,opposing,support,forbidden
        ref=initial.geom_xmat[w.fid].reshape(3,3).T@(initial.geom_xpos[obj]-initial.geom_xpos[w.fid]); start=initial.geom_xpos[obj].copy(); hold=initial.ctrl[aids].copy()
        for c in row['conditions']:
            assert np.allclose(c['zero_active_output_rad'],hold,rtol=0,atol=1e-10),'REFERENCE_MISMATCH'
            a=np.array(c['act_candidate_delta_rad']); p=np.array(c['ppo_candidate_delta_rad']); assert np.isfinite(a).all() and np.isfinite(p).all()
            assert np.all(np.abs(a)<=np.array([.002]*5+[.0002])+1e-10) and np.all(np.abs(p)<=np.array([.004]*5+[.001])+1e-10)
            for mode,delta in [('ZERO',np.zeros(6)),('ACT',a),('PPO',p),('FUSED',a+p)]:
                t=np.clip(hold+delta,lo,hi); assert np.max(np.abs(t-hold))<=.03
                d=mujoco.MjData(m); mujoco.mj_setState(m,d,saved,spec); mujoco.mj_forward(m,d)
                trace=[]
                for k in range(6):
                    d.ctrl[aids]=t; mujoco.mj_step(m,d); mujoco.mj_forward(m,d); S['preview_steps']+=1
                    f,op,support,bad=metrics(d); gap,pair=w.clearance(d); xyz=d.geom_xpos[obj].copy()
                    tilt=float(np.degrees(np.arccos(np.clip(d.geom_xmat[obj].reshape(3,3)[2,2],-1,1))))
                    slip=float(np.linalg.norm(d.geom_xmat[w.fid].reshape(3,3).T@(xyz-d.geom_xpos[w.fid])-ref)*1000)
                    reason=None
                    if not np.isfinite(np.r_[d.qpos,d.qvel,f,gap,slip,tilt]).all(): reason='NONFINITE'
                    elif bad or gap<=0 or max(f)>12: reason='CONTACT_OR_CLEARANCE_LIMIT'
                    elif np.any(d.qpos[qids]<lo-.003) or np.any(d.qpos[qids]>hi+.003): reason='ACTUAL_JOINT_LIMIT'
                    elif min(f)<.8 or not op or support or slip>5 or tilt>20: reason='GRASP_GATE'
                    trace.append(dict(step=k+1,force=f,clearance_mm=gap*1000,pair=pair,slip_mm=slip,tilt_deg=tilt,drift_mm=float(np.linalg.norm(xyz-start)*1000),reason=reason,bad=bad))
                    if reason: break
                S['results'].append(dict(ep=ep,condition=c['condition'],mode=mode,pass_=len(trace)==6 and trace[-1]['reason'] is None,trace=trace,target=t.tolist()))
        after=np.empty_like(saved); mujoco.mj_getState(m,initial,after,spec); assert np.array_equal(after,saved),'SOURCE_STATE_CHANGED'
        print('EP',ep,'PROBES COMPLETE',flush=True)
    S['counts']={mode:dict(total=sum(r['mode']==mode for r in S['results']),passed=sum(r['mode']==mode and r['pass_'] for r in S['results'])) for mode in ('ZERO','ACT','PPO','FUSED')}
    assert len(S['results'])==64
    S['status']='LOCAL_DYNAMICS_PROBE_COMPLETE'
except Exception as e:
    S['error']=repr(e); traceback.print_exc()
finally:
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p)==h for p,h in protected.items())
    if not S['frozen_unchanged']: S['status']='FROZEN_INTEGRITY_FAIL'
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    out=Path.home()/'B423_05_2_RESULTS.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(O/'SUMMARY.json','SUMMARY.json'); z.write(__file__,'run.py')
    print('FINAL',S['status'],S.get('counts'),out,flush=True)
