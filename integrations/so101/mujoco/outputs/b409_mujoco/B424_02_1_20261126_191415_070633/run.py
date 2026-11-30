"""B424.02.1: disposable MuJoCo expert replay and synchronized dataset pilot."""
import os, io, json, zipfile, hashlib, traceback, shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import mujoco
from PIL import Image

assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B424_02_1_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); O.mkdir(parents=True)
sha=lambda b: hashlib.sha256(b).hexdigest()
FROZEN_DIGEST='303218a6a4591edcf4e5a238ff0f7e1abaa2823a2fda5e2150b83f6dd06cc5bc'
NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
S=dict(stage='B424.02.1',status='BLOCKED',hardware=False,active_scale=0.0,training=False,physics_steps=0,episodes=[],image_stride=10,chunk_steps=50,units='MuJoCo radians (all six joint/position targets)',scope='right placement only; starts at successful post-lift states',mujoco_version=mujoco.__version__)
protected={}

def track(p, expected=None):
    h=sha(p.read_bytes()); assert expected is None or h==expected, f'HASH_MISMATCH {p}'
    protected[p]=h
    return p

def loadnp(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as a: return {k:a[k].copy() for k in a.files}

def archive(z,stage):
    return zipfile.ZipFile(io.BytesIO(z.read('archives/'+stage+'_RESULTS.zip')))


def collect(ep,z,initial,expected_steps,expected_model):
    row=dict(ep=ep,accepted=False,steps=0); S['episodes'].append(row)
    temp=O/f'EP{ep:02d}.partial'; temp.mkdir(); (temp/'front').mkdir(); (temp/'wrist').mkdir()
    renderer=None
    try:
        report=json.loads(z.read('SUMMARY.json'))
        r=next(r for r in report['results'] if r['ep']==ep and r['direction']=='right' and r['pass_'])
        assert r['attempts'][-1]['steps']==expected_steps and r['attempts'][-1]['stable_release_steps']>=40
        trace_name=next(n for n in z.namelist() if n.endswith('execute_placement_trace.json') and f'EP{ep:02d}_' in n and 'right' in n)
        trace=json.loads(z.read(trace_name)); assert len(trace)==expected_steps
        targets=np.asarray([r['target'] for r in trace],dtype=np.float64)
        phase=np.asarray([r['phase'] for r in trace]); assert targets.shape==(expected_steps,6) and np.isfinite(targets).all()
        row.update(trace=trace_name,trace_sha256=sha(z.read(trace_name)),initial_sha256=sha(initial['integration_state'].tobytes()))
        model_path=track(B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb',expected_model)
        m=mujoco.MjModel.from_binary_path(str(model_path)); spec=mujoco.mjtState.mjSTATE_INTEGRATION
        d=mujoco.MjData(m); trial=mujoco.MjData(m); render_d=mujoco.MjData(m)
        def ident(kind,n):
            i=mujoco.mj_name2id(m,kind,n); assert i>=0,n; return i
        j=np.array([ident(mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES]); q=m.jnt_qposadr[j]; v=m.jnt_dofadr[j]
        a=np.array([ident(mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in NAMES]); assert len(set(a))==6
        assert np.all(m.actuator_trnid[a,0]==j) and np.all(m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE)
        assert np.all(m.jnt_limited[j])
        lo=m.jnt_range[j,0].copy(); hi=m.jnt_range[j,1].copy(); mask=m.actuator_ctrllimited[a].astype(bool)
        lo[mask]=np.maximum(lo[mask],m.actuator_ctrlrange[a[mask],0]); hi[mask]=np.minimum(hi[mask],m.actuator_ctrlrange[a[mask],1])
        assert np.all(targets>=lo-1e-8) and np.all(targets<=hi+1e-8)
        obj=ident(mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom'); body=m.geom_bodyid[obj]
        pads=[{ident(mujoco.mjtObj.mjOBJ_GEOM,f'{side}_jaw_sph_tip{i}') for i in (1,2,3)} for side in ('fixed','moving')]
        for cam in ('front_cam','wrist_cam'): ident(mujoco.mjtObj.mjOBJ_CAMERA,cam)
        size=mujoco.mj_stateSize(m,spec)
        def get(data):
            x=np.empty(size); mujoco.mj_getState(m,data,x,spec); return x
        def restore(data,x): mujoco.mj_setState(m,data,x,spec); mujoco.mj_forward(m,data)
        def forces(data):
            f=np.zeros(2)
            for k in range(data.ncon):
                c=data.contact[k]; g,h=int(c.geom1),int(c.geom2)
                bg,bh=m.geom_bodyid[g],m.geom_bodyid[h]
                if body not in (bg,bh): continue
                other=h if bg==body else g
                for l,ids in enumerate(pads):
                    if other in ids:
                        cf=np.zeros(6); mujoco.mj_contactForce(m,data,k,cf); f[l]+=max(0.,float(cf[0]))
            return f
        x=initial['integration_state']; assert x.shape==(size,) and np.isfinite(x).all()
        restore(d,x); assert np.array_equal(get(d),x),'INITIAL_STATE_MISMATCH'
        for k in ('qpos','ctrl','qvel'):
            if k in initial: assert np.array_equal(getattr(d,k),initial[k]),k
        renderer=mujoco.Renderer(m,height=480,width=640)
        states=[]; velocities=[]; prior_ctrl=[]; integr=[]; post_xyz=[]; post_force=[]; times=[]; sample=[]; errs=[]; ferrs=[]
        lower_end=next(i for i,p in enumerate(phase) if p.startswith('RELEASE'))
        pre_names=[n for n in z.namelist() if n.endswith('PRE_RELEASE_STATE.npz') and (ep==18 or f'EP{ep:02d}/right/' in n)]
        final_names=[n for n in z.namelist() if n.endswith('FINAL_STATE.npz') and f'EP{ep:02d}/right/' in n]
        assert len(pre_names)==1
        def compare_checkpoint(name):
            ref=loadnp(z,name); err=float(np.max(np.abs(get(d)-ref['integration_state'])))
            assert np.allclose(d.qpos,ref['qpos'],atol=1e-6,rtol=0) and np.allclose(d.ctrl,ref['ctrl'],atol=1e-10,rtol=0), f'CHECKPOINT_MISMATCH {name}'
            assert np.allclose(get(d),ref['integration_state'],atol=1e-5,rtol=0),f'INTEGRATION_CHECKPOINT_MISMATCH {name}: {err}'
            return err
        for i,t in enumerate(targets):
            if i==lower_end: row['pre_release_state_max_error']=compare_checkpoint(pre_names[0])
            before=get(d); states.append(d.qpos[q].copy()); velocities.append(d.qvel[v].copy()); prior_ctrl.append(d.ctrl[a].copy()); integr.append(before); times.append(float(d.time))
            # Observation at t, before applying expert action at t. Render a separate data object.
            if i%10==0 or i==expected_steps-1 or (i>0 and phase[i]!=phase[i-1]):
                restore(render_d,before)
                for cam,folder in [('front_cam','front'),('wrist_cam','wrist')]:
                    renderer.update_scene(render_d,camera=cam); rgb=renderer.render().copy(); assert rgb.shape==(480,640,3) and rgb.dtype==np.uint8
                    Image.fromarray(rgb).save(temp/folder/f'{i:05d}.png')
                sample.append(i)
            assert np.array_equal(get(d),before),'RENDER_CHANGED_EXECUTION_STATE'
            # Exact original clone -> advance -> clone convention, including mj_forward.
            restore(trial,before); trial.ctrl[a]=t; mujoco.mj_step(m,trial); mujoco.mj_forward(m,trial); S['physics_steps']+=1; row['steps']+=1
            xyz=trial.geom_xpos[obj].copy(); force=forces(trial)
            e=float(np.max(np.abs(xyz-np.asarray(trace[i]['object_xyz'])))); f=float(np.max(np.abs(force-np.asarray(trace[i]['force_N'])))); errs.append(e); ferrs.append(f)
            row.update(max_xyz_error_m=max(errs),max_force_error_N=max(ferrs))
            assert np.isfinite(get(trial)).all() and np.isfinite(force).all()
            assert e<=1e-6 and f<=.02, f'REPLAY_DIVERGED step={i} xyz_error_m={e} force_error_N={f}'
            assert max(force)<=12+1e-8, f'FORCE_LIMIT step={i}'
            post_xyz.append(xyz); post_force.append(force); restore(d,get(trial))
        if final_names: row['final_state_max_error']=compare_checkpoint(final_names[0])
        row['final_checkpoint_available']=bool(final_names)
        sample=np.array(sample,dtype=np.int64); chunks=np.zeros((len(sample),50,6),np.float32); valid=np.zeros((len(sample),50),bool)
        for k,i in enumerate(sample):
            n=min(50,len(targets)-i); chunks[k,:n]=targets[i:i+n]; valid[k,:n]=True
        state=np.asarray(states); assert state.shape==targets.shape and np.isfinite(state).all()
        np.savez_compressed(temp/'ALIGNED.npz',state_rad=state,velocity_rad_s=np.asarray(velocities),previous_ctrl_rad=np.asarray(prior_ctrl),action_rad=targets,integration_state=np.asarray(integr),time_s=np.asarray(times),phase=phase,post_object_xyz_m=np.asarray(post_xyz),post_force_N=np.asarray(post_force),sample_indices=sample,action_chunk_rad=chunks,chunk_valid=valid,task=np.array('Place the object in the right container.'),episode=np.array(ep),joint_names=np.array(NAMES),dt_s=np.array(m.opt.timestep),model_sha256=np.array(expected_model))
        row.update(accepted=True,samples=int(len(sample)),dt_s=float(m.opt.timestep),valid_chunk_steps=int(valid.sum()))
        temp.rename(O/f'EP{ep:02d}'); print('EP',ep,'PASS',row['steps'],'SAMPLES',row['samples'],flush=True)
    except Exception as e:
        row.update(error=repr(e),accepted=False); traceback.print_exc(); shutil.rmtree(temp,ignore_errors=True)
    finally:
        if renderer is not None: renderer.close()

try:
    f=B/'B423_06/B423_06_FINAL_EVIDENCE.zip'
    if not f.is_file() or sha(f.read_bytes())!=FROZEN_DIGEST:
        f=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_06_FINAL_EVIDENCE*.zip') if sha(p.read_bytes())==FROZEN_DIGEST),f)
    track(f,FROZEN_DIGEST)
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('MANIFEST.json')); assert len(manifest)==31
        for r in manifest:
            b=z.read(r['archive']); assert len(b)==r['bytes'] and sha(b)==r['sha256']
        S['verified_b423_files']=len(manifest)
        # EP18 original generated grasp is NOT the later rebuilt EP18 state.
        with archive(z,'B423_02_3_4') as zi, archive(z,'B423_02_4_3') as zp:
            initial=loadnp(zi,'EP18_C1_V0_LIFT_STATE.npz')
            common=loadnp(zp,'GENERATED_COMMON_STATE.npz'); assert np.array_equal(initial['integration_state'],common['integration_state'])
            collect(18,zp,initial,1029,str(initial['model_sha256'].item()))
        for ep,stage,n in [(37,'B423_04_2',424),(56,'B423_04_1',424),(74,'B423_04_1',471)]:
            with archive(z,stage) as zp:
                initial=loadnp(zp,f'EP{ep}_C1_V0_LIFT_STATE.npz'); collect(ep,zp,initial,n,str(initial['model_sha256'].item()))
    accepted=[r for r in S['episodes'] if r['accepted']]; groups=[r['ep'] for r in accepted]
    S.update(accepted_episodes=len(accepted),aligned_steps=sum(r['steps'] for r in accepted),image_pairs=sum(r['samples'] for r in accepted),folds=[dict(test_ep=ep,train_eps=[x for x in groups if x!=ep]) for ep in groups] if len(groups)==4 else [],status='ALIGNED_DATASET_PASS' if len(groups)==4 else 'ALIGNED_DATASET_INCOMPLETE')
except Exception as e:
    S['error']=repr(e); traceback.print_exc()
finally:
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p.read_bytes())==h for p,h in protected.items())
    if not S['frozen_unchanged']: S['status']='FROZEN_INTEGRITY_FAIL'
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    # Failed/partial data are excluded; only accepted episode directories are archived.
    shutil.copy2(__file__,O/'run.py')
    manifest=[dict(archive=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p.read_bytes())) for p in sorted(O.rglob('*')) if p.is_file()]
    (O/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    out=Path.home()/'B424_02_1_RESULTS.zip'; tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(O))
    tmp.replace(out)
    print('FINAL',S['status'],'EPISODES',S.get('accepted_episodes',0),'ALIGNED',S.get('aligned_steps',0),'IMAGE_PAIRS',S.get('image_pairs',0),'FROZEN',S['frozen_unchanged'],'ARCHIVE',out,flush=True)
