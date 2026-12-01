import os,json,hashlib,types
from pathlib import Path
import numpy as np
import mujoco
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B410_23'; O.mkdir(exist_ok=True)
p=B/'B410_17/run.py'; s=p.read_text(); assert s.count('\nresults = []')==1
v=types.ModuleType('b41017'); exec(compile(s.split('\nresults = []')[0],str(p),'exec'),v.__dict__)
# A positive separating-axis gap is an independent conservative lower bound
# on Euclidean separation for two oriented boxes. No zero is waived.
raw_clearance = v.MarginWorld.clearance
zero_checks = []
def sat_gap(m,d,a,b):
    A=d.geom_xmat[a].reshape(3,3); C=d.geom_xmat[b].reshape(3,3)
    p=d.geom_xpos[b]-d.geom_xpos[a]
    axes=[*A.T,*C.T]+[np.cross(x,y) for x in A.T for y in C.T]
    gaps=[]
    for x in axes:
        norm=np.linalg.norm(x)
        if norm<1e-10: continue
        x=x/norm
        gaps.append(abs(p@x)-m.geom_size[a,:3]@np.abs(A.T@x)-m.geom_size[b,:3]@np.abs(C.T@x))
    return float(max(gaps))

def checked_clearance(w,d):
    best=0.05; pair=None
    for a,b in w.pairs:
        dist=float(mujoco.mj_geomDistance(w.m,d,a,b,0.05,None))
        if not np.isfinite(dist): raise RuntimeError('NONFINITE_GEOM_DISTANCE')
        if abs(dist)<=1e-10 and all(int(w.m.geom_type[g])==int(mujoco.mjtGeom.mjGEOM_BOX) for g in (a,b)):
            gap=sat_gap(w.m,d,a,b)
            if len(zero_checks)<2000:
                zero_checks.append(dict(pair=[w.name(a),w.name(b)],raw_mm=dist*1000,sat_mm=gap*1000,time=float(d.time),qpos=d.qpos.tolist(),ncon=int(d.ncon)))
            if gap>1e-6: dist=min(gap-1e-6,0.05)
        if dist<best: best=dist; pair=[w.name(a),w.name(b)]
    return best,pair
v.MarginWorld.clearance=checked_clearance

def save(name,data): (O/name).write_text(json.dumps(data,indent=2))
def world(ep,path):
    with np.load(path) as snap:
        w=v.MarginWorld(snap,B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
        if 'integration_state' in snap:
            mujoco.mj_setState(w.m,w.d,snap['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(w.m,w.d)
    return w
def bad(w,d):
    out=[]
    for c in d.contact[:d.ncon]:
        a,b=int(c.geom1),int(c.geom2); x,y=int(w.m.geom_bodyid[a]),int(w.m.geom_bodyid[b])
        if w.object_body in (x,y): blocked=(y if x==w.object_body else x) not in (0,w.object_body)
        elif (x==0)!=(y==0): blocked=(min(a,b),max(a,b)) not in w.baseline_pairs
        else: blocked=x!=y
        if blocked: out.append([w.name(a),w.name(b)])
    return out
def ep00():
    w=world(0,B/'B410_1/EP00_STEP90.npz'); m=w.m; d=w.d; start=d.geom_xpos[w.object_id].copy(); trace=[]
    rows=json.loads((B/'B410_20/P01/EP00_TRACE.json').read_text()); aids=np.array(w.aids); held=d.ctrl[aids].copy(); last=start.copy()
    # Reproduce recorded controls, then test holding the last accepted target in a disposable simulation.
    for i in range(len(rows)+100):
        d.ctrl[aids]=held; mujoco.mj_step(m,d); mujoco.mj_forward(m,d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        contacts=bad(w,d); all_contacts=[]
        for ci in range(d.ncon):
            c=d.contact[ci]; a,b=int(c.geom1),int(c.geom2)
            if w.object_body in (int(m.geom_bodyid[a]),int(m.geom_bodyid[b])):
                f=np.zeros(6); mujoco.mj_contactForce(m,d,ci,f)
                all_contacts.append(dict(pair=[w.name(a),w.name(b)],distance_mm=float(c.dist*1000),force=f.tolist()))
        drift=float(np.linalg.norm(d.geom_xpos[w.object_id]-start)*1000)
        trace.append(dict(step=i+1,drift_mm=drift,object_xyz=d.geom_xpos[w.object_id].tolist(),object_velocity=float(np.linalg.norm(d.cvel[w.object_body][3:])),contacts=contacts,object_contacts=all_contacts,object_cvel=d.cvel[w.object_body].tolist(),object_xfrc=d.xfrc_applied[w.object_body].tolist(),clearance_mm=w.clearance(d)[0]*1000))
        trace[-1]['center_velocity_m_s']=((d.geom_xpos[w.object_id]-last)/m.opt.timestep).tolist(); trace[-1]['gravity']=m.opt.gravity.tolist(); last=d.geom_xpos[w.object_id].copy()
        if contacts or drift>8: break
    save('EP00_HOLD_DIAGNOSTIC.json',trace)
    return dict(episode=0,status='DIAGNOSTIC_ONLY',last=trace[-1],held_initial_control_steps=len(trace))
def generate(w, old, profile):
    from scipy.optimize import least_squares
    from collections import Counter
    m,d=w.m,w.d; qids=np.array(w.qids); aids=np.array(w.aids)
    start=d.qpos[qids[:5]].copy(); w.start=start.copy(); w.gripper=float(d.qpos[qids[5]])
    w.objp=d.geom_xpos[w.object_id].copy(); w.objr=d.geom_xmat[w.object_id].reshape(3,3).copy()
    center,R=w.objp,w.objr; half=m.geom_size[w.object_id,:3].copy()
    assert int(m.geom_type[w.object_id])==int(mujoco.mjtGeom.mjGEOM_BOX)
    fixed=[v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)]
    moving=[v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)]
    radius=float(m.geom_size[fixed[2],0]); lo=w.lo+1e-5; hi=w.hi-1e-5
    for i,a in enumerate(aids[:5]):
        if m.actuator_ctrllimited[a]:
            lo[i]=max(lo[i],m.actuator_ctrlrange[a,0]+1e-5); hi[i]=min(hi[i],m.actuator_ctrlrange[a,1]-1e-5)
    assert np.all(lo<hi)
    w.lo=lo.copy(); w.hi=hi.copy()
    # Keep static and dynamic contact rules consistent, including self contact.
    original_check=w.check
    def check(q,return_geom=False):
        ok,reason=original_check(q,True)
        if ok and bad(w,d): ok,reason=False,'FORBIDDEN_CONTACT'
        return (ok,reason) if return_geom else ok
    w.check=check
    def fk(q):
        d.qpos[qids[:5]]=q; d.qpos[qids[5]]=w.gripper; d.qvel[:]=0
        mujoco.mj_forward(m,d)
        f=d.geom_xpos[fixed[2]].copy(); vec=d.geom_xpos[moving[2]]-f
        return f,vec/max(np.linalg.norm(vec),1e-9)
    def dist(g):
        local=R.T@(d.geom_xpos[g]-center); delta=np.abs(local)-half
        return float(np.linalg.norm(np.maximum(delta,0))+min(float(max(delta)),0)-m.geom_size[g,0])
    rng=np.random.default_rng(41022); seeds=[start,old[-1],old[len(old)//2]]
    seeds += [np.clip(old[-1]+rng.normal(0,.25,5),lo,hi) for _ in range(5)]
    stats=Counter(); goals=[]; attempts=[]
    w.margin=.001
    for axis in (0,1):
      for side in (-1,1):
       normal=R[:,axis]*side; direction=-normal
       for height in (-.45,0,.45):
        local=np.zeros(3); local[axis]=side*half[axis]; local[2]=height*half[2]
        for gap in (.002,.004,.006,.008):
         target=center+R@local+normal*(radius+gap)
         for seed in seeds:
          def residual(q):
            f,ax=fk(q); vec=d.geom_xpos[moving[2]]-f
            return np.r_[f-target,.012*(ax-(ax@direction)*direction),.4*max(0.,.020-vec@direction),.0015*(q-seed)]
          try: q=least_squares(residual,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=65).x
          except (ValueError,FloatingPointError): stats['IK_EXCEPTION']+=1; continue
          f,ax=fk(q); err=float(np.linalg.norm(f-target)); align=float(ax@direction); fixed_gap=min(dist(g) for g in fixed)
          ok,reason=w.check(q,True); clearance,pair=w.clearance(d)
          if err>.004 or align<.65: reason='GEOMETRY'
          elif fixed_gap<.001: reason='FIXED_PAD_MARGIN'
          elif ok: reason='PASS'
          stats[str(reason)]+=1
          row=dict(q=q.tolist(),reason=reason,axis=axis,side=side,height=height,gap_mm=gap*1000,error_mm=err*1000,alignment=align,fixed_gap_mm=fixed_gap*1000,clearance_mm=clearance*1000,closest_pair=pair,contacts=bad(w,d))
          attempts.append(row)
          if reason=='PASS' and not any(np.linalg.norm(q-np.array(g['q']))<.01 for g in goals): goals.append(row)
    goals.sort(key=lambda g:(abs(g['fixed_gap_mm']-4),g['error_mm'],-g['clearance_mm']))
    save(f'EP18_{profile}_IK.json',dict(counts=dict(stats),goals=goals,attempts=attempts))
    print(profile,'IK',dict(stats),'UNIQUE_GOALS',len(goals),flush=True)
    return [np.array(g['q']) for g in goals]

def ep18():
    reports=[]
    old=np.asarray(json.loads((B/'B410_14/EP18_PRECONTACT_ROUTE.json').read_text()))
    for profile in ('P01','P03'):
        w=world(18,B/f'B410_20/{profile}/EP18_SAFE_START.npz'); m=w.m; live=mujoco.MjData(m); trial=mujoco.MjData(m); initial=mujoco.MjData(m)
        v.clone_state(m,w.d,initial); qids=np.array(w.qids); aids=np.array(w.aids); vids=np.array([m.jnt_dofadr[j] for j in w.jids]); start=initial.qpos[qids[:5]].copy(); jaw=float(initial.qpos[qids[5]]); obj=initial.geom_xpos[w.object_id].copy()
        assert w.clearance(initial)[0]>=.012 and np.max(np.abs(initial.qvel[vids]))<=.03 and not bad(w,initial)
        w.start=start.copy(); w.gripper=jaw
        w.objp=initial.geom_xpos[w.object_id].copy(); w.objr=initial.geom_xmat[w.object_id].reshape(3,3).copy()
        w.lo=w.lo+1e-5; w.hi=w.hi-1e-5
        for i,a in enumerate(aids[:5]):
            if m.actuator_ctrllimited[a]:
                w.lo[i]=max(w.lo[i],m.actuator_ctrlrange[a,0]+1e-5)
                w.hi[i]=min(w.hi[i],m.actuator_ctrlrange[a,1]-1e-5)
        original_check=w.check
        def check(q,return_geom=False):
            ok,reason=original_check(q,True)
            if ok and bad(w,w.d): ok,reason=False,'FORBIDDEN_CONTACT'
            return (ok,reason) if return_geom else ok
        w.check=check
        cached=json.loads((B/'B410_22'/f'EP18_{profile}_IK.json').read_text())
        w.margin=.001
        goals=[np.array(g['q']) for g in cached['goals'] if w.check(np.array(g['q']))]
        reports.append(dict(profile=profile,generated_goals=len(goals)))
        for gi,goal in enumerate(goals[:12]):
            w.margin=.001
            route,method=v.planner.rrt_connect(w,start,goal,np.random.default_rng(41021+gi),iterations=1200,step=.10)
            r=dict(profile=profile,goal=gi,planning=method,approach_pass=False); reports.append(r)
            if route is None: continue
            route=np.asarray(route); v.clone_state(m,initial,live); trace=[]; failure=None; completed=0
            # Interpolate the validated polyline; use fixed targets until settled.
            points=[]
            for a,b in zip(route[:-1],route[1:]):
                n=max(1,int(np.ceil(np.max(np.abs(b-a))/.005)))
                points.extend(a+(b-a)*k/n for k in range(1,n+1))
            if not points: points=[goal.copy()]
            for k,q in enumerate(points):
                target=np.r_[q,jaw]
                if np.any(m.actuator_ctrllimited[aids] & ((target<m.actuator_ctrlrange[aids,0])|(target>m.actuator_ctrlrange[aids,1]))): failure='CTRL_RANGE'; break
                for attempt in range(120):
                    v.clone_state(m,live,trial); trial.ctrl[aids]=target
                    for _ in range(10):
                        mujoco.mj_step(m,trial); mujoco.mj_forward(m,trial)
                        if not np.isfinite(trial.qpos).all() or not np.isfinite(trial.qvel).all(): failure='NONFINITE'; break
                        contacts=bad(w,trial); distance,pair=w.clearance(trial); drift=float(np.linalg.norm(trial.geom_xpos[w.object_id]-obj))
                        if contacts or distance<=0 or drift>.008:
                            failure='PREDICTION_REJECTED'; r['rejected_state']=dict(point=k,contacts=contacts,clearance_mm=distance*1000,closest_pair=pair,drift_mm=drift*1000,time=float(trial.time),qpos=trial.qpos.tolist(),qvel=trial.qvel.tolist(),target=target.tolist()); break
                    if failure: break
                    # Commit identical checked block, not a new controller command.
                    v.clone_state(m,trial,live)
                    err=float(np.max(np.abs(live.qpos[qids]-target))); speed=float(np.max(np.abs(live.qvel[vids])))
                    trace.append(dict(point=k,error=err,speed=speed,clearance_mm=w.clearance(live)[0]*1000))
                    if err<=.004 and speed<=.03:
                        completed=k+1; break
                else: failure='TRACKING_TIMEOUT'
                if failure: break
            r.update(failure=failure,approach_pass=not failure,route_nodes=len(route),completed_points=completed)
            save(f'EP18_{profile}_G{gi}_TRACE.json',trace)
            if not failure:
                state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION)); mujoco.mj_getState(m,live,state,mujoco.mjtState.mjSTATE_INTEGRATION)
                np.savez_compressed(O/'EP18_PRECONTACT_STATE.npz',qpos=live.qpos,qvel=live.qvel,ctrl=live.ctrl,integration_state=state,episode=18,goal=goal,object_xyz=live.geom_xpos[w.object_id],object_rotation=live.geom_xmat[w.object_id]); save('EP18_ROUTE.json',route.tolist()); return dict(episode=18,status='APPROACH_PASS',trials=reports)
    return dict(episode=18,status='NO_DYNAMIC_ROUTE',trials=reports)
paths=list(v.FROZEN)+[B/f'B410_20/{p}/EP18_SAFE_START.npz' for p in ('P01','P03')]; before={str(p):v.sha(p) for p in paths}; results=[]
for fn in (ep00,ep18):
    try: r=fn()
    except Exception as e: r=dict(task=fn.__name__,status='ERROR',reason=repr(e))
    results.append(r); print(json.dumps(r),flush=True)
assert before=={str(p):v.sha(p) for p in paths}
save('ZERO_DISTANCE_CHECKS.json',zero_checks)
save('B410_23_FINAL.json',dict(results=results,frozen='UNMODIFIED',active_scale=0.0,hardware=False,grasp='NOT_TESTED',lift='NOT_TESTED'))
