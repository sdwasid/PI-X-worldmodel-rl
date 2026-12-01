"""B423.02.3.4: EP18 bounded incremental lift, EP37 initial-state check."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_02_3_4_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.02.3.4',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='virtual rigid attachment endpoint and straight segment screen; no grasp closure, dynamics or placement claim')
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

    archives={}
    for name,digest in (
        ('B423_02_3_2_RESULTS.zip','ab3d3767086511ec4abb25bac24563309b160988c109ba7af8a0b08dc7504a49'),
        ('B423_02_2_1_RESULTS.zip','6eb42d3e23d8e1ee08d4650cdf1b881e9ff7da97f874f38e74b439e215400848')):
        path=Path.home()/name
        assert sha(path)==digest, f'ARCHIVE_HASH: {path}'
        protected[path]=digest
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            archives[name]={n:json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
    prior=Path.home()/'B423_02_3_3_RESULTS.zip'
    assert sha(prior)=='2804fd8c45d5d28d19f5c98c6d2e4eeaeba9ed943a4a89ae174e630161498d35','PRIOR_ARCHIVE_HASH'
    protected[prior]=sha(prior)
    S['input_archives_verified']=True
    S['scope']='EP18 generated grasp and bounded incremental lift; EP37 static initial-state check only; no placement claim'
    for ep,rel in [(37,'B410_27/EP37/H15/EP37_PRECONTACT_STATE.npz'),(18,'B410_23/EP18_PRECONTACT_STATE.npz')]:
        snap=B/rel; protected[snap]=sha(snap)
        model=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'; protected[model]=sha(model)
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
        if ep==37:
            angle=float(np.degrees(np.arccos(np.clip(initial.geom_xmat[obj].reshape(3,3)[2,2],-1,1))))
            contacts=[dict(pair=[w.name(int(c.geom1)),w.name(int(c.geom2))],distance_mm=float(c.dist*1000)) for c in initial.contact[:initial.ncon] if obj in (int(c.geom1),int(c.geom2))]
            S['ep37_initial']=dict(tilt_deg=angle,object_xyz=orig.tolist(),contacts=contacts,status='DEFERRED_REQUIRES_NEW_INITIAL_STATE')
            print('EP37_INITIAL',json.dumps(S['ep37_initial']),flush=True)
            continue
        jaw=float(initial.qpos[qids[5]])
        joints=archives['B423_02_2_1_RESULTS.zip'][f'EP{ep}_JOINT_SCREEN.json']
        rows=archives['B423_02_3_2_RESULTS.zip'][f'EP{ep}_CLOSURE_SCREEN.json']
        pre={r['candidate']:np.array(r['pregrasp']['q'],dtype=float) for r in joints}
        plans=[]
        for r in rows:
            if not r['closure_geometry_pass'] or (ep==37 and not r['prior_joint_screen_pass']): continue
            # Prefer small positive pad gaps, not initial penetration. At most two per source candidate.
            valid=[c for c in r['candidates'] if c['reason']=='DUAL_NEAR_CONTACT' and not c['contacts']]
            valid.sort(key=lambda c:(c['fixed_gap_mm']<0,abs(c['fixed_gap_mm']-.1),c['moving_gap_mm']))
            for i,c in enumerate(valid[:2]): plans.append((r['candidate'],i,pre[r['candidate']],c))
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
                elif x!=y: forbidden.append([w.name(a),w.name(b)])
            opposing=any(a@b<=-.8 for a in normals[0] for b in normals[1]); return forces,opposing,support,forbidden

        def attempt(cid,variant,preq,c):
            d=mujoco.MjData(m); trial=mujoco.MjData(m); fk=mujoco.MjData(m)
            prev.v.clone_state(m,initial,d)
            trace=[]; iktrace=[]; stage='APPROACH'; r=dict(candidate=cid,variant=variant,grasp=False,lift=False,status='FAIL')
            target=d.ctrl[aids].copy(); close_q=np.array(c['q'],dtype=float)
            sign=float(np.sign(float(c['jaw_rad'])-jaw)); assert sign!=0
            ref=None; z0=None; maxslip=0.; force_goal=1.4
            def step(t,require_grasp=False):
                nonlocal maxslip
                t=np.asarray(t,dtype=float)
                assert t.shape==(6,) and np.isfinite(t).all() and np.all(t>=lo-1e-8) and np.all(t<=hi+1e-8),'CONTROL_LIMIT'
                assert len(trace)<12000,'STEP_BUDGET'
                prev.v.clone_state(m,d,trial)
                trial.ctrl[aids]=t; mujoco.mj_step(m,trial); S['physics_steps']+=1; mujoco.mj_forward(m,trial)
                f,op,support,bad=metrics(trial); gap,pair=w.clearance(trial)
                xyz=trial.geom_xpos[obj].copy(); rot=trial.geom_xmat[obj].reshape(3,3)
                angle=float(np.degrees(np.arccos(np.clip(rot[2,2],-1,1))))
                slip=0. if ref is None else float(np.linalg.norm(trial.geom_xmat[w.fid].reshape(3,3).T@(xyz-trial.geom_xpos[w.fid])-ref)*1000)
                if ref is not None: maxslip=max(maxslip,slip)
                reason=None
                if not (np.isfinite(trial.qpos).all() and np.isfinite(trial.qvel).all() and np.isfinite(f).all() and np.isfinite(gap)): reason='NONFINITE'
                elif bad or gap<=0 or max(f)>12: reason='CONTACT_OR_CLEARANCE_LIMIT'
                elif np.any(trial.qpos[qids]<lo-.003) or np.any(trial.qpos[qids]>hi+.003): reason='ACTUAL_JOINT_LIMIT'
                elif stage in ('APPROACH','SEAT') and max(f)>.8: reason='PREMATURE_CONTACT'
                elif stage not in ('LIFT','FINAL_HOLD') and np.linalg.norm(xyz-orig)>.008: reason='OBJECT_DRIFT'
                elif require_grasp and (min(f)<.8 or not op or slip>5 or angle>20): reason='GRASP_LOST_OR_TILT'
                elif stage=='FINAL_HOLD' and support: reason='SUPPORT_REMAINS'
                row=dict(stage=stage,force=f,opposing=op,support=support,bad=bad,clearance_mm=gap*1000,closest_pair=pair,object_xyz=xyz.tolist(),q=trial.qpos[qids].tolist(),target=t.tolist(),slip_mm=slip,tilt_deg=angle,reason=reason,accepted=reason is None)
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
            def regulate(require_grasp=False):
                f,_,_,_=metrics(d)
                delta=float(np.clip(.00035*(force_goal-min(f)),-.00015,.0004))
                if max(f)>4.: delta=min(delta,-.00015)
                target[5]=np.clip(target[5]+sign*delta,lo[5],hi[5]); return step(target,require_grasp)
            try:
                # Existing initial state and open jaw, never overwrite live qpos with candidate.
                assert np.max(np.abs(target-d.qpos[qids]))<.04,'INITIAL_TRACKING_ERROR'
                assert abs(target[5]-jaw)<.04,'INITIAL_JAW_ERROR'
                target[5]=jaw
                move_arm(preq)
                stage='SEAT'; move_arm(close_q)
                stage='CLOSE'; streak=0
                for k in range(1500):
                    target[5]=np.clip(target[5]+sign*.0005,lo[5],hi[5]); ok=step(target)
                    streak=streak+1 if ok else 0
                    if streak>=5 and min(trace[-1]['force'])>=force_goal: break
                    if target[5] in (lo[5],hi[5]): raise RuntimeError('JAW_LIMIT')
                else: raise RuntimeError('CLOSE_TIMEOUT')
                stage='HOLD'; streak=0
                for k in range(240):
                    ok=regulate(); streak=streak+1 if ok else 0
                    if streak>=40: break
                else: raise RuntimeError('HOLD_LOST')
                r['grasp']=True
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
                r.update(status='FAIL',phase=stage,reason=str(e))
            r.update(steps=len(trace),max_slip_mm=maxslip,last=trace[-1] if trace else None)
            (OUT/f'EP{ep}_C{cid}_V{variant}_IK.json').write_text(json.dumps(iktrace,indent=2))
            (OUT/f'EP{ep}_C{cid}_V{variant}_TRACE.json').write_text(json.dumps(trace,indent=2))
            return r
        for cid,variant,preq,c in plans:
            r=attempt(cid,variant,preq,c); results.append(r); print('RESULT',ep,json.dumps(r),flush=True)
            if r['lift']: break
        S['episodes'][-1]['grasp_pass']=any(r['grasp'] for r in results)
        S['episodes'][-1]['lift_pass']=any(r['lift'] for r in results)
    S['status']='EP18_BOUNDED_LIFT_PASS' if any(r['ep']==18 and r['lift_pass'] for r in S['episodes']) else 'EP18_BOUNDED_LIFT_INCOMPLETE'
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items())
    (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_02_3_4_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zz:
        for f in OUT.iterdir(): zz.write(f,f.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
