import os,json,hashlib,types
from pathlib import Path
import numpy as np
import mujoco
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B410_21'; O.mkdir(exist_ok=True)
p=B/'B410_17/run.py'; s=p.read_text(); assert s.count('\nresults = []')==1
v=types.ModuleType('b41017'); exec(compile(s.split('\nresults = []')[0],str(p),'exec'),v.__dict__)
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
    rows=json.loads((B/'B410_20/P01/EP00_TRACE.json').read_text()); aids=np.array(w.aids)
    # Reproduce recorded controls, then test holding the last accepted target in a disposable simulation.
    for i in range(len(rows)+100):
        d.ctrl[aids]=rows[min(i,len(rows)-1)]['target']; mujoco.mj_step(m,d); mujoco.mj_forward(m,d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        contacts=bad(w,d); drift=float(np.linalg.norm(d.geom_xpos[w.object_id]-start)*1000)
        trace.append(dict(step=i+1,drift_mm=drift,object_xyz=d.geom_xpos[w.object_id].tolist(),object_velocity=float(np.linalg.norm(d.cvel[w.object_body][3:])),contacts=contacts,clearance_mm=w.clearance(d)[0]*1000))
        if contacts or drift>8: break
    save('EP00_REPLAY_DIAGNOSTIC.json',trace)
    return dict(episode=0,status='DIAGNOSTIC_ONLY',last=trace[-1],replayed_recorded_steps=min(len(trace),len(rows)))
def ep18():
    reports=[]
    old=np.asarray(json.loads((B/'B410_14/EP18_PRECONTACT_ROUTE.json').read_text()))
    for profile in ('P01','P03'):
        w=world(18,B/f'B410_20/{profile}/EP18_SAFE_START.npz'); m=w.m; live=mujoco.MjData(m); trial=mujoco.MjData(m); initial=mujoco.MjData(m)
        v.clone_state(m,w.d,initial); qids=np.array(w.qids); aids=np.array(w.aids); vids=np.array([m.jnt_dofadr[j] for j in w.jids]); start=initial.qpos[qids[:5]].copy(); jaw=float(initial.qpos[qids[5]]); obj=initial.geom_xpos[w.object_id].copy()
        assert w.clearance(initial)[0]>=.012 and np.max(np.abs(initial.qvel[vids]))<=.03 and not bad(w,initial)
        w.margin=.001
        goals=[old[-1]]
        for g in v.planner.make_grasp_candidates(w):
            if g['best_q'] is not None: goals.append(np.asarray(g['best_q']))
        for gi,goal in enumerate(goals[:10]):
            w.margin=.001
            route,method=v.planner.rrt_connect(w,start,goal,np.random.default_rng(41021+gi),iterations=800,step=.10)
            r=dict(profile=profile,goal=gi,planning=method,approach_pass=False); reports.append(r)
            if route is None: continue
            route=np.asarray(route); v.clone_state(m,initial,live); trace=[]; failure=None
            # Interpolate the validated polyline; use fixed targets until settled.
            points=[]
            for a,b in zip(route[:-1],route[1:]):
                n=max(1,int(np.ceil(np.max(np.abs(b-a))/.015)))
                points.extend(a+(b-a)*k/n for k in range(1,n+1))
            for k,q in enumerate(points):
                target=np.r_[q,jaw]
                if np.any(m.actuator_ctrllimited[aids] & ((target<m.actuator_ctrlrange[aids,0])|(target>m.actuator_ctrlrange[aids,1]))): failure='CTRL_RANGE'; break
                for attempt in range(120):
                    v.clone_state(m,live,trial); trial.ctrl[aids]=target
                    for _ in range(10):
                        mujoco.mj_step(m,trial); mujoco.mj_forward(m,trial)
                        if not np.isfinite(trial.qpos).all() or not np.isfinite(trial.qvel).all(): failure='NONFINITE'; break
                        if bad(w,trial) or w.clearance(trial)[0]<=0 or np.linalg.norm(trial.geom_xpos[w.object_id]-obj)>.008: failure='PREDICTION_REJECTED'; break
                    if failure: break
                    # Commit identical checked block, not a new controller command.
                    v.clone_state(m,trial,live)
                    err=float(np.max(np.abs(live.qpos[qids]-target))); speed=float(np.max(np.abs(live.qvel[vids])))
                    trace.append(dict(point=k,error=err,speed=speed,clearance_mm=w.clearance(live)[0]*1000))
                    if err<=.004 and speed<=.03: break
                else: failure='TRACKING_TIMEOUT'
                if failure: break
            r.update(failure=failure,approach_pass=not failure,route_nodes=len(route),completed_points=0 if not trace else trace[-1]['point']+1)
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
save('B410_21_FINAL.json',dict(results=results,frozen='UNMODIFIED',active_scale=0.0,hardware=False,grasp='NOT_TESTED',lift='NOT_TESTED'))
