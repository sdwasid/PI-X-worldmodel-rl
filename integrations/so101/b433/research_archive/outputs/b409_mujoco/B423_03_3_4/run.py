"""B423.03.3.4: Multi-scene RRT approach, closure and bounded lift."""
import os, json, hashlib, zipfile, types, traceback
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
assert os.environ.get('ACTIVE_SCALE')=='0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_03_3_4_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.03.3.4',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='virtual rigid attachment endpoint and straight segment screen; no grasp closure, dynamics or placement claim')
protected={}
S['scope']='simulation-only generated approach, force-regulated closure and lift from saved precontact state; no historical control replay or placement claim'
try:
    f=Path.home()/'B421_07_FINAL_EVIDENCE.zip'; protected[f]=sha(f)
    with zipfile.ZipFile(f) as z:
        manifest=json.loads(z.read('MANIFEST.json'))
        for r in manifest:
            assert hashlib.sha256(z.read(r['archive'])).hexdigest()==r['sha256']
            if r['archive'].startswith('experiments/'):
                p=B/r['archive'].removeprefix('experiments/'); assert sha(p)==r['sha256'],str(p); protected[p]=r['sha256']
    S['verified_b421_files']=len(manifest)
    f=B/'B422_09/B422_09_FINAL_EVIDENCE.zip'; assert sha(f)=='99e2af1a07fddd1e302ff5526239d599240fd7b20a7c99480807456b29893892'; protected[f]=sha(f)
    p=B/'B410_23/run.py'; protected[p]=sha(p); source=p.read_text(); anchor='\npaths=list(v.FROZEN)'; assert source.count(anchor)==1
    prev=types.ModuleType('b423_static'); exec(compile(source.split(anchor)[0],str(p),'exec'),prev.__dict__)

    digest='d49f3a68aa022f6cb4b5ebee42c2426f0f1adec1aa0600796f89760ec8164f93'
    prior=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_2_3_RESULTS*.zip') if sha(p)==digest),None)
    assert prior is not None,'PRIOR_ARCHIVE_MISSING_OR_HASH_MISMATCH'
    protected[prior]=digest
    right=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_02_4_3_RESULTS*.zip') if sha(p)=='63125cf92dad07d3dd5068d6316e989b6cf8456d931d6007151d9e5d6be135ae'),None)
    assert right is not None,'RIGHT_SUCCESS_ARCHIVE_MISSING'
    protected[right]=sha(right)
    with zipfile.ZipFile(prior) as zz:
        assert zz.testzip() is None
        report=json.loads(zz.read('SUMMARY.json'))
        assert report['episodes_with_margin']==5 and report['frozen_unchanged']
        rows_by_ep={ep:json.loads(zz.read(f'EP{ep:02d}_CLOSURE_SCREEN.json')) for ep in (0,18,37,56,74)}
        for ep in rows_by_ep:
            name=f'EP{ep:02d}_REBUILT_STATE.npz'
            (OUT/name).write_bytes(zz.read(name))
    failed_digest='c49d1b17e6e9ee14ff622951fa15f47dc6cf31fc4e0f4da8e0196662427fc040'
    failed=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_3_RESULTS*.zip') if sha(p)==failed_digest),None)
    assert failed is not None,'PREVIOUS_DYNAMICS_ARCHIVE_MISSING'
    protected[failed]=failed_digest
    S['input_archives_verified']=True
    S['scope']='simulation-only RRT approach, force closure and bounded lift from synthetic reset; no placement claim'
    resume_digest='88172d85684468c98fb4463d710bc7309ee466217a05d0453af49775a575d0f8'
    resume=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_3_3_RESULTS*.zip') if sha(p)==resume_digest),None)
    assert resume is not None,'RESUME_ARCHIVE_MISSING_OR_HASH_MISMATCH'
    protected[resume]=resume_digest
    with zipfile.ZipFile(resume) as rz:
        assert rz.testzip() is None
        old_report=json.loads(rz.read('SUMMARY.json'))
        assert old_report['pass_count']==1 and old_report['frozen_unchanged']
        old_ep37=old_report['preserved_ep37']
        assert old_ep37['lift_pass']
        for name in rz.namelist():
            if name.endswith(('_SEAT_STATE.npz','_HOLD_START.npz')) or name=='EP37_C1_V0_LIFT_STATE.npz':
                assert Path(name).name==name
                (OUT/name).write_bytes(rz.read(name))
    S['preserved_ep37']=old_ep37
    S['preview_steps']=0
    S['scope']='simulation-only resume from saved hold-start states; joint arm/jaw six-step prediction; EP37 preserved; no placement claim'
    for ep in (0,18,56,74):
        snap=OUT/f'EP{ep:02d}_REBUILT_STATE.npz'; protected[snap]=sha(snap)
        model=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'; protected[model]=sha(model)
        with np.load(snap,allow_pickle=False) as nn:
            assert sha(model)==str(nn['model_sha256'].item())
            state=nn['integration_state'].copy()
        w=prev.world(ep,snap); m=w.m; initial=w.d; obj=w.object_id
        qids=np.array(w.qids); aids=np.array(w.aids)
        lo=np.array([m.jnt_range[j,0] for j in w.jids]); hi=np.array([m.jnt_range[j,1] for j in w.jids])
        assert all(m.jnt_limited[j] for j in w.jids)
        for i,a in enumerate(aids):
            if m.actuator_ctrllimited[a]:
                lo[i]=max(lo[i],m.actuator_ctrlrange[a,0]); hi[i]=min(hi[i],m.actuator_ctrlrange[a,1])
        assert np.all(lo<hi)
        fixed={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)}
        moving={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)}
        w.pairs=[(a,b) for a,b in w.pairs if not ((a==obj and b in fixed|moving) or (b==obj and a in fixed|moving))]
        orig=initial.geom_xpos[obj].copy()
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        assert state.shape==(mujoco.mj_stateSize(m,spec),)
        mujoco.mj_setState(m,initial,state,spec); mujoco.mj_forward(m,initial)
        orig=initial.geom_xpos[obj].copy()
        plans=[]
        for r in rows_by_ep[ep]:
            if not r['closure_geometry_pass']: continue
            valid=[c for c in r['candidates'] if c['reason']=='DUAL_NEAR_CONTACT' and not c['contacts'] and c['actual_margin_rad']>=.005-1e-8]
            valid.sort(key=lambda c:(c['fixed_gap_mm']<0,abs(c['fixed_gap_mm']-.1),-c['nonpad_clearance_mm']))
            if valid:
                plans.append((r['candidate'],0,np.asarray(r['route'],dtype=float),float(r['pregrasp']['jaw_rad']),valid[0]))
        assert plans, f'NO_ELIGIBLE_CANDIDATES_EP{ep}'
        results=[]
        S['episodes'].append(dict(ep=ep,planned_attempts=len(plans),attempts=results))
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

        def attempt(cid,variant,route,jaw,c):
            d=mujoco.MjData(m); trial=mujoco.MjData(m); fk=mujoco.MjData(m)
            prev.v.clone_state(m,initial,d)
            trace=[]; iktrace=[]; stage='APPROACH'; r=dict(candidate=cid,variant=variant,grasp=False,lift=False,status='FAIL')
            target=d.ctrl[aids].copy(); close_q=np.array(c['q'],dtype=float)
            sign=float(np.sign(float(c['jaw_rad'])-jaw)); assert sign!=0
            ref=None; z0=None; maxslip=0.; force_goal=1.4
            def step(t,require_grasp=False,preview=False):
                nonlocal maxslip
                t=np.asarray(t,dtype=float)
                assert t.shape==(6,) and np.isfinite(t).all() and np.all(t>=lo-1e-8) and np.all(t<=hi+1e-8),'CONTROL_LIMIT'
                assert len(trace)<20000,'STEP_BUDGET'
                prev.v.clone_state(m,d,trial)
                trial.ctrl[aids]=t; mujoco.mj_step(m,trial); S['physics_steps']+=1; mujoco.mj_forward(m,trial)
                f,op,support,bad=metrics(trial); gap,pair=w.clearance(trial)
                xyz=trial.geom_xpos[obj].copy(); rot=trial.geom_xmat[obj].reshape(3,3)
                angle=float(np.degrees(np.arccos(np.clip(rot[2,2],-1,1))))
                slip=0. if ref is None else float(np.linalg.norm(trial.geom_xmat[w.fid].reshape(3,3).T@(xyz-trial.geom_xpos[w.fid])-ref)*1000)
                if ref is not None and not preview: maxslip=max(maxslip,slip)
                reason=None
                if not (np.isfinite(trial.qpos).all() and np.isfinite(trial.qvel).all() and np.isfinite(f).all() and np.isfinite(gap)): reason='NONFINITE'
                elif bad or gap<=0 or max(f)>12: reason='CONTACT_OR_CLEARANCE_LIMIT'
                elif np.any(trial.qpos[qids]<lo-.003) or np.any(trial.qpos[qids]>hi+.003): reason='ACTUAL_JOINT_LIMIT'
                elif stage in ('OPEN','APPROACH','SEAT') and max(f)>.8: reason='PREMATURE_CONTACT'
                elif stage not in ('LIFT','FINAL_HOLD') and np.linalg.norm(xyz-orig)>.008: reason='OBJECT_DRIFT'
                elif require_grasp and (min(f)<.8 or not op or slip>5 or angle>20): reason='GRASP_LOST_OR_TILT'
                elif stage=='FINAL_HOLD' and support: reason='SUPPORT_REMAINS'
                row=dict(stage=stage,force=f,opposing=op,support=support,bad=bad,clearance_mm=gap*1000,closest_pair=pair,object_xyz=xyz.tolist(),q=trial.qpos[qids].tolist(),target=t.tolist(),slip_mm=slip,tilt_deg=angle,reason=reason,accepted=reason is None)
                if preview:
                    S['preview_steps']+=1
                    return row
                trace.append(row)
                if reason: raise RuntimeError(reason)
                prev.v.clone_state(m,trial,d)
                return min(f)>=.8 and op
            def move_arm(q):
                nonlocal target
                start=target[:5].copy(); q=np.asarray(q)
                n=max(1,int(np.ceil(np.max(np.abs(q-start))/.001)))
                for k in range(1,n+1):
                    target[:5]=start+(q-start)*k/n; step(target)
                for k in range(160):
                    step(target)
                    if np.max(np.abs(d.qpos[qids[:5]]-q))<.004: return
                raise RuntimeError('ARM_TRACKING_TIMEOUT')
            rejected=Counter()
            def horizon_preview(t, count=6, require_grasp=False):
                nonlocal d
                original=d
                rollout=mujoco.MjData(m)
                prev.v.clone_state(m,original,rollout)
                rows=[]
                try:
                    d=rollout
                    for _ in range(count):
                        row=step(t,require_grasp,preview=True)
                        rows.append(row)
                        if row['reason']: break
                        prev.v.clone_state(m,trial,rollout)
                finally:
                    d=original
                return rows
            def force_step(require_grasp=False,closing=False):
                f,op,_,_=metrics(d)
                # Fast travel only before contact; use small bidirectional increments thereafter.
                if closing and max(f)<.05:
                    deltas=[.0005,.00025,.0001,0.]
                else:
                    deltas=[0.,.0001,.00005,.000025,-.000025,-.00005,-.0001,-.00015,-.0003,-.0005]
                if stage=='HOLD':
                    deltas=[0.,.000025,.00005,.0001,.0002,.0003,.0005,-.000025,-.00005,-.0001,-.0002,-.0003,-.0005]
                candidates=[]
                for delta in deltas:
                    t=target.copy(); t[5]=np.clip(t[5]+sign*delta,lo[5],hi[5])
                    if stage=='HOLD':
                        rows=horizon_preview(t)
                        invalid=next((row for row in rows if row['reason']),None)
                        if invalid:
                            rejected[invalid['reason']]+=1
                            continue
                        forces=np.asarray([row['force'] for row in rows])
                        weakest=forces.min(axis=1)
                        # Penalize weak contact throughout the horizon, not only on the first step.
                        score=20*float(np.maximum(.8-weakest,0).sum())+5*sum(not row['opposing'] for row in rows)+float(np.abs(forces-force_goal).mean())+.1*float(np.abs(forces[:,0]-forces[:,1]).mean())
                        candidates.append((score,t))
                        continue
                    row=step(t,require_grasp,preview=True)
                    if row['reason']:
                        rejected[row['reason']]+=1; continue
                    ff=row['force']; good=min(ff)>=.8 and row['opposing']
                    if closing and max(f)<.05 and max(ff)<.05:
                        score=10.+(.0005-delta)*1000
                    else:
                        score=(0 if good else 3)+sum(abs(x-force_goal) for x in ff)+.1*abs(ff[0]-ff[1])
                        if not good and max(ff)<.05: score+=10
                    candidates.append((score,t))
                if not candidates: raise RuntimeError('NO_SAFE_FORCE_CANDIDATE')
                target[:]=min(candidates,key=lambda x:x[0])[1]
                return step(target,require_grasp)
            lift_diagnostics=[]
            def regulate(require_grasp=False):
                if stage not in ('LIFT','FINAL_HOLD'):
                    return force_step(require_grasp)
                desired=target.copy()
                current=d.ctrl[aids].copy()
                choices=[]
                # Search the requested arm progress jointly with jaw adjustment.
                # Never commit an unsafe preview, and retain the strict grasp gate.
                scales=(1.,.5,.25,0.) if stage=='LIFT' else (1.,)
                deltas=(0.,.000025,-.000025,.00005,-.00005,.0001,-.0001,.0002,-.0002,.0003,-.0003,.0005,-.0005)
                reasons=Counter()
                for scale in scales:
                    arm=current[:5]+scale*(desired[:5]-current[:5])
                    if np.max(np.abs(arm-current[:5]))>.03+1e-10: continue
                    for delta in deltas:
                        t=current.copy(); t[:5]=arm
                        t[5]=np.clip(current[5]+sign*delta,lo[5],hi[5])
                        rows=horizon_preview(t,6,True)
                        invalid=next((row for row in rows if row['reason']),None)
                        if invalid is not None:
                            rejected[invalid['reason']]+=1; reasons[invalid['reason']]+=1
                            continue
                        ff=np.asarray([row['force'] for row in rows])
                        score=float(np.abs(ff-force_goal).mean()+.1*np.abs(ff[:,0]-ff[:,1]).mean())
                        choices.append((score,t,scale))
                    # Prefer the largest safe progress; only retreat to smaller progress if necessary.
                    if choices: break
                if not choices:
                    lift_diagnostics.append(dict(stage=stage,reason='NO_SAFE_JOINT_FORCE_CANDIDATE',rejections=dict(reasons),desired=desired.tolist(),current=current.tolist()))
                    raise RuntimeError('NO_SAFE_JOINT_FORCE_CANDIDATE')
                score,t,scale=min(choices,key=lambda x:x[0])
                lift_diagnostics.append(dict(stage=stage,scale=scale,score=score,rejections=dict(reasons)))
                ok=step(t,True)
                # Keep the requested arm endpoint for subsequent tracking iterations.
                target[5]=t[5]
                return ok
            try:
                seat=OUT/f'EP{ep}_C{cid}_V{variant}_SEAT_STATE.npz'
                with np.load(seat,allow_pickle=False) as nn:
                    assert str(nn['model_sha256'].item())==sha(model)
                    saved=nn['integration_state'].copy(); target=nn['target'].copy(); saved_ctrl=nn['ctrl'].copy()
                spec=mujoco.mjtState.mjSTATE_INTEGRATION
                assert saved.shape==(mujoco.mj_stateSize(m,spec),) and np.isfinite(saved).all()
                mujoco.mj_setState(m,d,saved,spec); mujoco.mj_forward(m,d)
                assert np.array_equal(d.ctrl,saved_ctrl) and np.allclose(d.ctrl[aids],target,rtol=0,atol=1e-10)
                f,op,support,bad=metrics(d); gap,pair=w.clearance(d)
                assert support and not bad and gap>0 and max(f)<=.8,'UNSAFE_SEAT_STATE'
                assert np.max(np.abs(d.qpos[qids]-target))<.004,'SEAT_TRACKING_ERROR'
                r['seat_restored']=True
                # Restore the exact prior hold-start state instead of replaying closure.
                hold=OUT/f'EP{ep}_C{cid}_V{variant}_HOLD_START.npz'
                with np.load(hold,allow_pickle=False) as nn:
                    assert str(nn['model_sha256'].item())==sha(model)
                    saved=nn['integration_state'].copy(); target=nn['target'].copy(); saved_ctrl=nn['ctrl'].copy()
                assert saved.shape==(mujoco.mj_stateSize(m,spec),) and np.isfinite(saved).all()
                mujoco.mj_setState(m,d,saved,spec); mujoco.mj_forward(m,d)
                assert np.array_equal(d.ctrl,saved_ctrl) and np.allclose(d.ctrl[aids],target,rtol=0,atol=1e-10)
                f,op,support,bad=metrics(d); gap,pair=w.clearance(d)
                assert not bad and gap>0 and min(f)>=.8 and max(f)<=12 and op,'UNSAFE_HOLD_START'
                r['hold_start_restored']=True
                stage='HOLD'; streak=0
                spec=mujoco.mjtState.mjSTATE_INTEGRATION
                def save_hold_state(label):
                    state=np.empty(mujoco.mj_stateSize(m,spec))
                    mujoco.mj_getState(m,d,state,spec)
                    np.savez_compressed(OUT/f'EP{ep}_C{cid}_V{variant}_{label}.npz',integration_state=state,target=target.copy(),ctrl=d.ctrl.copy(),model_sha256=sha(model))
                # Original HOLD_START is preserved verbatim.
                best_streak=0
                for k in range(240):
                    ok=regulate(); streak=streak+1 if ok else 0
                    best_streak=max(best_streak,streak)
                    if streak>=40: break
                else:
                    r['best_hold_streak']=best_streak
                    save_hold_state('HOLD_FAILED')
                    raise RuntimeError('HOLD_LOST')
                r['best_hold_streak']=best_streak
                r['grasp']=True
                save_hold_state('HOLD_PASS')
                # Actual held object-to-fixed-pad transform, not the old virtual attachment.
                R=d.geom_xmat[w.fid].reshape(3,3).copy()
                pos=d.geom_xpos[obj].copy(); ref=R.T@(pos-d.geom_xpos[w.fid]); relative_R=R.T@d.geom_xmat[obj].reshape(3,3)
                z0=float(pos[2]); q=target[:5].copy()
                initial_axis=(R@relative_R)[:,2].copy()
                stage='LIFT'
                for h in np.linspace(.0005,.060,120):
                    goal=pos+np.array([0.,0.,h]); seed=q.copy()
                    alpha=min(1.,float(h)/.015)
                    axis_goal=(1-alpha)*initial_axis+alpha*np.array([0.,0.,1.]); axis_goal/=np.linalg.norm(axis_goal)
                    lower=np.maximum(lo[:5]+1e-6,seed-.03)
                    upper=np.minimum(hi[:5]-1e-6,seed+.03)
                    def residual(x):
                        fk.qpos[:]=d.qpos; fk.qpos[qids[:5]]=x; mujoco.mj_forward(m,fk)
                        Rf=fk.geom_xmat[w.fid].reshape(3,3); pred=fk.geom_xpos[w.fid]+Rf@ref
                        axis=(Rf@relative_R)[:,2]
                        return np.r_[pred-goal,.03*(axis-axis_goal),.001*(x-seed)]
                    sol=least_squares(residual,np.clip(seed,lower,upper),bounds=(lower,upper),max_nfev=80)
                    q=sol.x; res=residual(q)
                    axis=(fk.geom_xmat[w.fid].reshape(3,3)@relative_R)[:,2]
                    predicted_tilt=float(np.degrees(np.arccos(np.clip(axis[2],-1,1))))
                    iktrace.append(dict(height_mm=float(h*1000),position_error_mm=float(np.linalg.norm(res[:3])*1000),predicted_tilt_deg=predicted_tilt,max_joint_increment_rad=float(np.max(np.abs(q-seed))),nfev=int(sol.nfev),seed=seed.tolist(),solution=q.tolist()))
                    if not np.isfinite(res).all() or predicted_tilt>20: raise RuntimeError('LIFT_TASK_TILT_ERROR')
                    if np.linalg.norm(res[:3])>.002 or np.linalg.norm(res[3:6])/.03>2*np.sin(np.deg2rad(10)): raise RuntimeError('LIFT_TASK_IK_ERROR')
                    # Bound joint increments even if IK changes branch.
                    if np.max(np.abs(q-seed))>.03+1e-10: raise RuntimeError('LIFT_IK_JUMP')
                    target[:5]=q
                    for k in range(60):
                        regulate(True)
                        if np.max(np.abs(d.qpos[qids[:5]]-q))<.004: break
                    else: raise RuntimeError('LIFT_TRACKING_TIMEOUT')
                stage='FINAL_HOLD'
                for k in range(40): regulate(True)
                r['rise_mm']=float((d.geom_xpos[obj,2]-z0)*1000)
                r['lift']=r['rise_mm']>=50
                if not r['lift']: raise RuntimeError('RISE_INSUFFICIENT')
                r['status']='LIFT_PASS'
                spec=mujoco.mjtState.mjSTATE_INTEGRATION
                state=np.empty(mujoco.mj_stateSize(m,spec)); mujoco.mj_getState(m,d,state,spec)
                np.savez_compressed(OUT/f'EP{ep}_C{cid}_V{variant}_LIFT_STATE.npz',integration_state=state,qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),object_xyz=d.geom_xpos[obj].copy(),model_sha256=sha(model))
            except Exception as e:
                r.update(status='FAIL',lift=False,phase=stage,reason=str(e))
                if r['grasp']:
                    save_hold_state('LIFT_FAILED')
            closure=[x for x in trace if x['stage']=='CLOSE']
            if closure:
                r['closure_diagnostics']=dict(steps=len(closure),final_target_rad=closure[-1]['target'][5],final_actual_rad=closure[-1]['q'][5],peak_force_N=[max(x['force'][j] for x in closure) for j in (0,1)],first_contact_step=next((i+1 for i,x in enumerate(closure) if max(x['force'])>0),None))
            r.update(steps=len(trace),max_slip_mm=maxslip,last=trace[-1] if trace else None,preview_rejections=dict(rejected))
            (OUT/f'EP{ep}_C{cid}_V{variant}_JOINT_FORCE.json').write_text(json.dumps(lift_diagnostics,indent=2))
            (OUT/f'EP{ep}_C{cid}_V{variant}_IK.json').write_text(json.dumps(iktrace,indent=2))
            (OUT/f'EP{ep}_C{cid}_V{variant}_TRACE.json').write_text(json.dumps(trace,indent=2))
            return r
        for cid,variant,route,jaw,c in plans:
            r=attempt(cid,variant,route,jaw,c); results.append(r); print('RESULT',ep,json.dumps(r),flush=True)
            if r['lift']: break
        S['episodes'][-1]['grasp_pass']=any(r['grasp'] for r in results)
        S['episodes'][-1]['lift_pass']=any(r['lift'] for r in results)
    S['new_pass_count']=sum(r['lift_pass'] for r in S['episodes']); S['pass_count']=1+S['new_pass_count']; S['status']='MULTI_SCENE_LIFT_PASS' if S['pass_count']==5 else 'MULTI_SCENE_LIFT_INCOMPLETE'
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items())
    (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_03_3_4_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zz:
        for f in OUT.iterdir(): zz.write(f,f.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
