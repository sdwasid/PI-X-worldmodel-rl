import os,json,types
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=Path('/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B410_28/H15/C'); O.mkdir(exist_ok=True)
p=B/'B410_23/run.py'; s=p.read_text(); anchor='\npaths=list(v.FROZEN)'; assert s.count(anchor)==1
prev=types.ModuleType('b41023'); exec(compile(s.split(anchor)[0],str(p),'exec'),prev.__dict__)
snap=Path('/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B410_27/EP37/H15/EP37_PRECONTACT_STATE.npz'); protected=list(prev.v.FROZEN)+[snap]; hashes={str(p):prev.v.sha(p) for p in protected}
w=prev.world(37,snap); m=w.m; initial=w.d; qids=np.array(w.qids); aids=np.array(w.aids); vids=np.array([m.jnt_dofadr[j] for j in w.jids]); obj=w.object_id
fixed={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)}
moving={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)}
assert not prev.bad(w,initial)
lo=np.array([m.jnt_range[j,0] for j in w.jids]); hi=np.array([m.jnt_range[j,1] for j in w.jids]); assert all(m.jnt_limited[j] for j in w.jids)
for i,a in enumerate(aids):
    if m.actuator_ctrllimited[a]: lo[i]=max(lo[i],m.actuator_ctrlrange[a,0]); hi[i]=min(hi[i],m.actuator_ctrlrange[a,1])
assert np.all(lo<hi)
fk=mujoco.MjData(m); orig=initial.geom_xpos[obj].copy(); base=initial.ctrl[aids].copy()
def metrics(d):
    forces=[0.,0.]; normals=[[],[]]; forbidden=[]; support=False
    for i in range(d.ncon):
        c=d.contact[i]; a,b=int(c.geom1),int(c.geom2); x,y=int(m.geom_bodyid[a]),int(m.geom_bodyid[b]); f=np.zeros(6); mujoco.mj_contactForce(m,d,i,f)
        if w.object_body in (x,y):
            other=b if x==w.object_body else a; body=int(m.geom_bodyid[other])
            if body==0: support=True; continue
            if body==w.object_body: continue
            k=0 if other in fixed else 1 if other in moving else -1
            if k<0: forbidden.append([w.name(a),w.name(b)]); continue
            forces[k]+=max(0.,float(f[0])); normals[k].append(np.array(c.frame[:3])*(1 if x==w.object_body else -1))
        elif x!=y: forbidden.append([w.name(a),w.name(b)])
    opposing=any(a@b<=-.8 for a in normals[0] for b in normals[1]); return forces,opposing,support,forbidden
# Preserve SAT check, excluding only intentional pad/object pairs.
w.pairs=[(a,b) for a,b in w.pairs if not ((a==obj and b in fixed|moving) or (b==obj and a in fixed|moving))]
def run(rate, force_goal):
    d=mujoco.MjData(m); prev.v.clone_state(m,initial,d); trace=[]; stage='CLOSE'; r={'rate':rate,'force_goal_N':force_goal,'grasp':False,'lift':False}; jaw=float(base[5]); target=base.copy()
    def gap(q):
        fk.qpos[:]=d.qpos; fk.qpos[qids[5]]=q; mujoco.mj_forward(m,fk); return np.linalg.norm(fk.geom_xpos[w.fid]-fk.geom_xpos[w.mid])
    sign=-1 if gap(max(lo[5],jaw-.005))<gap(min(hi[5],jaw+.005)) else 1
    def step(t):
        assert np.isfinite(t).all() and np.all(t>=lo-1e-8) and np.all(t<=hi+1e-8)
        d.ctrl[aids]=t; mujoco.mj_step(m,d); mujoco.mj_forward(m,d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all(): raise RuntimeError('NONFINITE')
        f,op,support,bad=metrics(d); gapmm,pair=w.clearance(d); xyz=d.geom_xpos[obj].copy(); row=dict(stage=stage,force=f,opposing=op,support=support,bad=bad,clearance_mm=gapmm*1000,closest_pair=pair,object_xyz=xyz.tolist(),q=d.qpos[qids].tolist(),target=t.tolist()); trace.append(row)
        if bad or gapmm<=0 or max(f)>12: raise RuntimeError('CONTACT_OR_CLEARANCE_LIMIT')
        if stage!='LIFT' and np.linalg.norm(xyz-orig)>.008: raise RuntimeError('OBJECT_DRIFT')
        return min(f)>=.8 and op
    def regulate():
        # Position servo feedback from measured bilateral normal forces.
        f,op,_,bad=metrics(d)
        if bad or max(f)>12: raise RuntimeError('CONTACT_LIMIT')
        error=force_goal-min(f)
        delta=float(np.clip(.00035*error,-.00015,.0004))
        if max(f)>4.0: delta=min(delta,-.00015)
        target[5]=np.clip(target[5]+sign*delta,lo[5],hi[5])
        return step(target)
    try:
        streak=0
        for i in range(1500):
            target[5]=np.clip(target[5]+sign*rate,lo[5],hi[5]); ok=step(target); streak=streak+1 if ok else 0
            if streak>=5 and min(trace[-1]['force'])>=force_goal: break
            if target[5] in (lo[5],hi[5]): raise RuntimeError('JAW_LIMIT')
        else: raise RuntimeError('CLOSE_TIMEOUT')
        stage='HOLD'
        streak=0
        for i in range(240):
            ok=regulate()
            streak=streak+1 if ok else 0
            if streak>=40: break
        else: raise RuntimeError('HOLD_LOST')
        r['grasp']=True
        # Lift using Cartesian fixed-pad position and orientation constraints.
        stage='LIFT'; q=target[:5].copy(); pos=d.geom_xpos[w.fid].copy(); rot=d.geom_xmat[w.fid].copy(); ref=d.geom_xpos[obj]-pos; z0=float(d.geom_xpos[obj,2]); slip=0.
        for h in np.linspace(0.000125,.060,480):
            goal=pos+np.array([0,0,h]); seed=q.copy()
            def residual(x):
                fk.qpos[:]=d.qpos; fk.qpos[qids[:5]]=x; mujoco.mj_forward(m,fk)
                return np.r_[fk.geom_xpos[w.fid]-goal,0.055*(fk.geom_xmat[w.fid]-rot),.001*(x-seed)]
            q=least_squares(residual,np.clip(seed,lo[:5],hi[:5]),bounds=(lo[:5],hi[:5]),max_nfev=80).x
            if np.linalg.norm(residual(q)[:3])>.002: raise RuntimeError('LIFT_IK_ERROR')
            # Pause before upward motion until both pads have a force reserve.
            for j in range(100):
                f,op,_,bad=metrics(d)
                if min(f)>=max(1.0,force_goal*.85) and max(f)<=4.0 and op: break
                if not regulate(): raise RuntimeError('PRELIFT_CONTACT_LOST')
                slip=max(slip,float(np.linalg.norm(d.geom_xpos[obj]-d.geom_xpos[w.fid]-ref)))
                if slip>.005: raise RuntimeError('SLIP_LIMIT')
            else: raise RuntimeError('FORCE_RESERVE_TIMEOUT')
            target[:5]=q
            for j in range(100):
                if not regulate(): raise RuntimeError('LIFT_CONTACT_LOST')
                slip=max(slip,float(np.linalg.norm(d.geom_xpos[obj]-d.geom_xpos[w.fid]-ref)))
                if slip>.005: raise RuntimeError('SLIP_LIMIT')
                if j>=4 and np.max(np.abs(d.qpos[qids[:5]]-q))<.0015: break
            else: raise RuntimeError('LIFT_TRACKING_TIMEOUT')
        for j in range(40):
            if not regulate() or trace[-1]['support']: raise RuntimeError('FINAL_HOLD_FAILED')
            if np.linalg.norm(d.geom_xpos[obj]-d.geom_xpos[w.fid]-ref)>.005: raise RuntimeError('FINAL_SLIP')
        r['rise_mm']=float((d.geom_xpos[obj,2]-z0)*1000); r['lift']=r['rise_mm']>=50; r['status']='LIFT_PASS' if r['lift'] else 'RISE_INSUFFICIENT'
    except Exception as e: r.update(status='FAIL',phase=stage,reason=str(e))
    r['max_rise_from_precontact_mm']=max((x['object_xyz'][2]-orig[2])*1000 for x in trace) if trace else 0.; r['steps']=len(trace); r['last']=trace[-1] if trace else None
    (O/f'TRACE_{rate}_{force_goal}.json').write_text(json.dumps(trace,indent=2)); return r
results=[]
for rate,force_goal in ((.0005,1.6),):
    r=run(rate,force_goal); results.append(r); print(json.dumps(r),flush=True)
    if r['lift']: break
assert hashes=={str(p):prev.v.sha(p) for p in protected}
(O/'B410_25_FINAL.json').write_text(json.dumps(dict(results=results,grasp_pass=any(r['grasp'] for r in results),lift_pass=any(r['lift'] for r in results),frozen='UNMODIFIED',active_scale=0.,hardware=False),indent=2))
