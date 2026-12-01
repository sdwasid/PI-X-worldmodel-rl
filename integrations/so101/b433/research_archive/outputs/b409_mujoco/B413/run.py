"""B413: bounded simulation-only task orchestration; no policy training.
Reuses B412.04 guarded lift and B412.09 transfer definitions, not its experiment loop.
"""
import os, json, hashlib, traceback, types, time
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/'B413'; OUT.mkdir(parents=True,exist_ok=True)
MAX_SECONDS=120.0
MAX_PROBES=30000
MAX_COMMITS=1500
TASKS={'Pick up the object and place it on the right.':'right','Pick up the object and place it on the left.':'left'}
summary=dict(stage='B413',status='STARTED',scope='task state machine from replayed grasp; hybrid lift and explicit symbolic routing with guarded geometric placement, NOT autonomous VLA placement',active_scale=0.,hardware=False,budget_per_route=dict(seconds=MAX_SECONDS,prediction_checks=MAX_PROBES,commits=MAX_COMMITS),results=[])
def save():
    p=OUT/'B413_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
for stage,ep in ((26,18),(30,37)):
    folder=B/f'B410_{stage}'; manifest=folder/f'B410_{stage}_FINAL.json'
    protected[manifest]=sha(manifest)
    for name,digest in json.loads(manifest.read_text())['sha256'].items():
        for p in (B/name,folder/f'FROZEN_EP{ep}'/name):
            assert sha(p)==digest, f'FROZEN_HASH_MISMATCH: {p}'
            protected[p]=digest
for rel in ('B411_06/joint_ppo.zip','B411_06/B411_06_FINAL.json','B412_04/run.py','B412_04/B412_04_FINAL.json','B412_08/B412_08_FINAL.json'):
    p=B/rel; protected[p]=sha(p)
# Compile only definitions; no previous-stage summaries or training are executed.
p=B/'B412_04/run.py'; source=p.read_text(); anchor='\nv=None\n'; assert source.count(anchor)==1
prefix=source.split(anchor)[0]; assert prefix.count('\nsave()\n')==1
prefix=prefix.replace('\nsave()\n','\n',1)
g=types.ModuleType('b41204_defs'); exec(compile(prefix,str(p),'exec'),g.__dict__)
prior=json.loads((B/'B412_04/B412_04_FINAL.json').read_text()); assert prior['status']=='LANGUAGE_CONTRAST_PASS'
protected.update(g.old.protected)
def place(c,direction,route,deadline):
    m,d,w=c.m,c.d,c.w; fk=mujoco.MjData(m); trial=c.trial; clone=g.old.prev.v.clone_state
    def gid(name):
        i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name); assert i>=0,name; return i
    bins=[gid('b409_bin1_physical_floor'),gid('b386_visual_bin2_floor')]
    cam=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'front_cam'); assert cam>=0
    # Camera-right axis; explicit symbolic router, not a learned goal selector.
    right=d.cam_xmat[cam].reshape(3,3)[:,0]
    bins.sort(key=lambda i: float(d.geom_xpos[i]@right)); goal_id=bins[direction=='right']; center=d.geom_xpos[goal_id].copy()
    bin_index=1 if goal_id==gid('b409_bin1_physical_floor') else 2
    walls=[gid(f'b386_visual_bin{bin_index}_{x}') for x in ('left','right','near','far')]
    all_walls=[gid(f'b386_visual_bin{k}_{x}') for k in (1,2) for x in ('left','right','near','far')]
    def extent(data,i): return np.abs(data.geom_xmat[i].reshape(3,3))@m.geom_size[i,:3]
    wall_top=max(float(d.geom_xpos[i,2]+extent(d,i)[2]) for i in all_walls)
    support_ids={i for i in range(m.ngeom) if int(m.geom_bodyid[i])==0 and (w.name(i) or '').startswith(('b409_table_','b409_bin1_physical_floor'))}
    support_ids.add(goal_id)
    def supports(data):
        return [int(x.geom2) if int(x.geom1)==c.obj else int(x.geom1) for x in data.contact[:data.ncon] if c.obj in (int(x.geom1),int(x.geom2)) and int(m.geom_bodyid[int(x.geom2) if int(x.geom1)==c.obj else int(x.geom1)])==0]
    def inside(data):
        # Conservative footprint containment within the designated floor footprint.
        return bool(np.all(np.abs(data.geom_xpos[c.obj,:2]-center[:2])+extent(data,c.obj)[:2] <= m.geom_size[goal_id,:2]-.004))
    pos=d.geom_xpos[w.fid].copy(); rot=d.geom_xmat[w.fid].copy(); obj=d.geom_xpos[c.obj].copy(); jaw=float(d.ctrl[c.a[5]])
    def gap(q):
        fk.qpos[:]=d.qpos; fk.qpos[c.q[5]]=q; mujoco.mj_forward(m,fk); return np.linalg.norm(fk.geom_xpos[w.fid]-fk.geom_xpos[w.mid])
    sign=-1 if gap(max(c.lo[5],jaw-.005))<gap(min(c.hi[5],jaw+.005)) else 1
    from collections import Counter
    rejects=Counter()
    ref_local=c.reset_state.geom_xmat[w.fid].reshape(3,3).T@c.ref
    def slips(data):
        relative=data.geom_xpos[c.obj]-data.geom_xpos[w.fid]
        return (float(np.linalg.norm(data.geom_xmat[w.fid].reshape(3,3).T@relative-ref_local)*1000),float(np.linalg.norm(relative-c.ref)*1000))
    trace=[]; probes=0; row=dict(route=route,events=[],bin_index=bin_index,target_xy=center[:2].tolist(),camera_right_axis=right.tolist(),placement_pass=False,phase='TRANSFER',max_slip_mm=0.)
    def budget():
        if time.monotonic() >= deadline or probes >= MAX_PROBES or len(trace) >= MAX_COMMITS:
            raise RuntimeError('PLACEMENT_BUDGET_EXHAUSTED')
    def transition(phase):
        row['phase']=phase; row['events'].append(dict(phase=phase,steps=len(trace),probes=probes))
        print('PHASE',direction,route,phase,flush=True)
    def valid(data,phase):
        nonlocal probes
        budget(); probes+=1
        f,opp,support,bad=c.metrics(data); slip,world_slip=slips(data)
        def reject(reason):
            rejects[reason]+=1
            return False,f,slip
        if bad: return reject('FORBIDDEN_CONTACT:'+str(bad[0]))
        if max(f)>12: return reject('FORCE_LIMIT')
        if w.clearance(data)[0]<=0: return reject('CLEARANCE')
        relative=rot.reshape(3,3).T@data.geom_xmat[w.fid].reshape(3,3)
        angle=float(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))
        if phase in ('TRANSFER','LOWER') and angle>np.deg2rad(20): return reject('ORIENTATION')
        ids=supports(data)
        if any(i not in support_ids for i in ids): return reject('WRONG_SUPPORT')
        if phase=='TRANSFER' and ids: return reject('TRANSFER_SUPPORT')
        if phase in ('LOWER','RELEASE') and any(i!=goal_id for i in ids): return reject('WRONG_TARGET_SUPPORT')
        if phase in ('TRANSFER','LOWER'):
            if min(f)<.8: return reject('LOW_FORCE')
            if not opp: return reject('NORMALS')
            if slip>5: return reject('LOCAL_SLIP')
        return True,f,slip
    def step(target,phase):
        nonlocal jaw
        budget()
        current=d.ctrl[c.a].copy()
        # Search a short feedback sequence, not a constant jaw command.
        # Each node holds a separately integrated state.
        best=None
        current=d.ctrl[c.a].copy()
        # Prefer full motion; try smaller arm increments only on rejection.
        for fraction in (1.,.5,.25,0.):
            for dj in (0.,.00012,-.00012,.0003,-.0003,.0006,-.0006,.0012,-.0012):
                t=current.copy(); t[:5]=np.clip(current[:5]+fraction*(target[:5]-current[:5]),c.lo[:5],c.hi[:5]); t[5]=np.clip(jaw+sign*dj,c.lo[5],c.hi[5]); clone(m,d,trial)
                ok=True; cost=0.
                for _ in range(3):
                    c.advance(trial,t); good,f,slip=valid(trial,phase)
                    if not good: ok=False; break
                    cost+=sum((x-2.5)**2 for x in f)+.2*(f[0]-f[1])**2+.1*slip**2
                if ok and (best is None or cost<best[0]): best=(cost,t)
            if best is not None: break
        if best is not None:
            best=best[1]
        else:
            best=None
            for fraction in (1.,.5,.25,0.):
                arm=np.clip(current[:5]+fraction*(target[:5]-current[:5]),c.lo[:5],c.hi[:5])
                beam=[(0.,d,current.copy(),None)]
                for depth in range(3):
                    nxt=[]
                    for cost,state,previous,first in beam:
                        measured=state.qpos[c.q[5]]
                        f0,_,_,_=c.metrics(state)
                        # Include both measured and commanded jaw positions.
                        offsets=(0.,.00006,-.00006,.00015,-.00015,.0003,-.0003,.0006,-.0006,.0012,-.0012)
                        jaws=np.unique(np.clip(np.r_[previous[5]+sign*np.asarray(offsets),measured+sign*np.asarray(offsets)],c.lo[5],c.hi[5]))
                        for j in jaws:
                            t=np.r_[arm,j]
                            clone(m,state,trial); c.advance(trial,t)
                            good,f,slip=valid(trial,phase)
                            if not good: continue
                            merit=sum((x-2.5)**2 for x in f)+.4*(f[0]-f[1])**2+.1*slip**2
                            merit+=2.*sum(max(0.,1.5-x)**2 for x in f)
                            node=(cost+merit,t.copy(),t.copy() if first is None else first)
                            # Keep only the best three branches to bound computation.
                            if len(nxt)<3 or node[0]<nxt[-1][0]:
                                state_copy=mujoco.MjData(m); clone(m,trial,state_copy)
                                nxt.append((node[0],state_copy,node[1],node[2]))
                                nxt.sort(key=lambda x:x[0]); nxt=nxt[:3]
                    beam=nxt
                    if not beam: break
                if beam:
                    best=beam[0][3]; break
        if best is None:
            row['failure_state']=dict(qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),force_N=list(c.metrics(d)[0]))
            raise RuntimeError('NO_SAFE_TRANSFER_ACTION')
        clone(m,d,trial); c.advance(trial,best); ok,f,slip=valid(trial,phase)
        if not ok: raise RuntimeError('COMMIT_REJECTED')
        clone(m,trial,d); jaw=float(best[5]); row['max_slip_mm']=max(row['max_slip_mm'],slip)
        _,world_slip=slips(d)
        row['max_world_relative_change_mm']=max(row.get('max_world_relative_change_mm',0.),world_slip)
        trace.append(dict(phase=phase,object_xyz=d.geom_xpos[c.obj].tolist(),force_N=list(f),slip_mm=slip,world_relative_change_mm=world_slip,target=best.tolist(),arm_fraction=fraction))
        if len(trace)%50==0:
            print('TRANSFER_CONTROL',direction,len(trace),'FORCE',f,'SLIP_MM',slip,flush=True)
    def move(goal,phase):
        start=d.geom_xpos[w.fid].copy(); n=max(1,int(np.ceil(np.linalg.norm(goal-start)/.0005)))
        for idx in range(1,n+1):
            budget()
            targetpos=start+(goal-start)*idx/n; seed=d.qpos[c.q[:5]].copy()
            def solve_position(goal,seed):
                # Five arm axes: position is a hard acceptance criterion,
                # orientation is a secondary preference.
                def err(x,weight):
                    fk.qpos[:]=d.qpos; fk.qpos[c.q[:5]]=x
                    mujoco.mj_forward(m,fk)
                    return np.r_[fk.geom_xpos[w.fid]-goal,
                                 weight*(fk.geom_xmat[w.fid]-rot),
                                 .00005*(x-seed)]
                best=None
                for weight in (.02,.005,.001,0.):
                    q=least_squares(lambda x:err(x,weight),np.clip(seed,c.lo[:5],c.hi[:5]),bounds=(c.lo[:5],c.hi[:5]),max_nfev=80).x
                    e=float(np.linalg.norm(err(q,0.)[:3]))
                    if best is None or e<best[0]: best=(e,q)
                    if e<=.0002: return q,e
                return best[1],best[0]
            q,ik_error=solve_position(targetpos,seed)
            if ik_error>.0005:
                row['ik_failure']=dict(waypoint=idx,target_xyz=targetpos.tolist(),error_mm=ik_error*1000,seed=seed.tolist(),solution=q.tolist())
                raise RuntimeError('PLACEMENT_IK_ERROR')
            bias=np.zeros(3)
            for k in range(80):
                step(np.r_[q,jaw],phase)
                if phase=='LOWER' and goal_id in supports(d) and inside(d): return
                err=targetpos-d.geom_xpos[w.fid]
                trace[-1]['tracking_error_mm']=float(np.linalg.norm(err)*1000)
                trace[-1]['waypoint']=idx
                trace[-1]['orientation_error_deg']=float(np.degrees(np.arccos(np.clip((np.trace(rot.reshape(3,3).T@d.geom_xmat[w.fid].reshape(3,3))-1)/2,-1,1))))
                if k>=3 and np.linalg.norm(err)<=.0005: break
                if k%4==3:
                    bias=np.clip(bias+.5*err,-.004,.004)
                    seed=d.qpos[c.q[:5]].copy()
                    q,comp_error=solve_position(targetpos+bias,seed)
                    if comp_error>.0005:
                        q,_=solve_position(targetpos,seed)
            else:
                row['tracking_failure']=dict(waypoint=idx,target_xyz=targetpos.tolist(),actual_xyz=d.geom_xpos[w.fid].tolist(),error_mm=float(np.linalg.norm(err)*1000),bias_mm=(bias*1000).tolist())
                raise RuntimeError('PLACEMENT_TRACKING_TIMEOUT')
            if idx==1 or idx%10==0: print('PLACEMENT_PROGRESS',c.ep,direction,phase,idx,n,flush=True)
    try:
        row['slip_metric']='gripper-local translation relative to lift-start; original world-relative metric retained separately'
        row['initial_local_slip_mm'],row['initial_world_relative_change_mm']=slips(d)
        row['max_slip_mm']=row['initial_local_slip_mm']
        row['target_floor_collision_mask']=[int(m.geom_contype[goal_id]),int(m.geom_conaffinity[goal_id])]
        assert row['initial_local_slip_mm']<=5.,'INITIAL_LOCAL_SLIP_LIMIT'
        # Rise until the full object clears both box walls, then transfer horizontally.
        extra=max(0.,wall_top+.012-(obj[2]-extent(d,c.obj)[2]))
        if route=='DIRECT_OR_DIAGONAL':
            # If already over the destination footprint, do not add unnecessary rise.
            # Otherwise use a diagonal approach to the same clearance waypoint.
            if not inside(d):
                transition('TRANSFER_DIAGONAL')
                goal=pos.copy(); goal[:2]+=center[:2]-obj[:2]; goal[2]+=extra
                move(goal,'TRANSFER')
        elif route=='UP_OVER':
            transition('CLEAR_WALLS')
            if extra>0: move(pos+np.array([0.,0.,extra]),'TRANSFER')
            transition('TRANSFER_HORIZONTAL')
            goal=d.geom_xpos[w.fid].copy(); goal[:2]+=center[:2]-d.geom_xpos[c.obj,:2]; move(goal,'TRANSFER')
        else: raise ValueError(route)
        transition('LOWER'); goal=d.geom_xpos[w.fid].copy(); goal[2]+=center[2]+extent(d,goal_id)[2]+extent(d,c.obj)[2]-.001-d.geom_xpos[c.obj,2]; move(goal,'LOWER')
        assert goal_id in supports(d) and inside(d),'NO_TARGET_SUPPORT'
        transition('RELEASE'); arm=d.ctrl[c.a].copy(); stable=0
        for i in range(800):
            budget()
            arm[5]=np.clip(arm[5]-sign*.0005,c.lo[5],c.hi[5]); clone(m,d,trial); c.advance(trial,arm)
            ok,f,_=valid(trial,'RELEASE'); assert ok,'RELEASE_UNSAFE'; clone(m,trial,d)
            supported=goal_id in supports(d) and inside(d); speed=float(np.linalg.norm(d.cvel[w.object_body][3:])); stable=stable+1 if supported and max(f)<.05 and speed<.01 else 0
            trace.append(dict(phase='RELEASE',object_xyz=d.geom_xpos[c.obj].tolist(),force_N=f,speed=speed,target=arm.tolist()))
            if stable>=40: break
        row['placement_pass']=stable>=40; transition('DONE' if row['placement_pass'] else 'RELEASE_INCOMPLETE'); row['stable_release_steps']=stable; row['status']='PLACEMENT_PASS' if row['placement_pass'] else 'RELEASE_TIMEOUT'
    except Exception as e: row.update(status='FAIL',reason=str(e))
    row['prediction_calls']=probes; row['prediction_rejections']=dict(rejects); row['final_object_xyz']=d.geom_xpos[c.obj].tolist(); row['final_inside']=inside(d); row['steps']=len(trace); (OUT/f'EP{c.ep}_{direction}_{route}_placement_trace.json').write_text(json.dumps(trace)); return row
# Keep one successful lift per instruction, reuse it for alternative transfer routes.
# The snapshot contains full integration state and the exact variant MJB for later experiments.
def cache_lift(c,direction):
    state_type=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(c.m,state_type)); mujoco.mj_getState(c.m,c.d,state,state_type)
    p=OUT/f'EP18_{direction}_LIFT_STATE.npz'; model=OUT/f'EP18_{direction}_MODEL.mjb'
    mujoco.mj_saveModel(c.m,str(model),None)
    np.savez_compressed(p,integration_state=state,ref=c.ref,z0=c.z0,reset_gripper_rotation=c.reset_state.geom_xmat[c.w.fid],qpos=c.d.qpos,ctrl=c.d.ctrl)
    data=mujoco.MjData(c.m); mujoco.mj_setState(c.m,data,state,state_type); mujoco.mj_forward(c.m,data)
    assert np.allclose(data.qpos,c.d.qpos,rtol=0,atol=1e-12)
    assert np.allclose(data.qvel,c.d.qvel,rtol=0,atol=1e-12)
    assert np.allclose(data.ctrl,c.d.ctrl,rtol=0,atol=1e-12)
    return data,dict(state=p.name,model=model.name,state_sha256=sha(p),model_sha256=sha(model),mujoco_version=mujoco.__version__,same_model_restore_pass=True)

def main():
    model=g.h.PPO.load(str(g.MODEL),device='cpu'); v=g.Vision()
    try:
        v.load_vla()
        for task,direction in TASKS.items():
            row=dict(task=task,direction=direction,episode_id=18,phase='ROUTE',attempts=[],placement_pass=False)
            summary['results'].append(row); save()
            try:
                # Explicit finite routing, reject unknown tasks instead of defaulting to left.
                assert TASKS[task]==direction
                c=g.old.Case(18)
                # Each direction owns its own model; rebuild renderer on model switch.
                for renderer in v.renderers.values(): renderer.close()
                v.renderers.clear()
                floor_id=mujoco.mj_name2id(c.m,mujoco.mjtObj.mjOBJ_GEOM,'b386_visual_bin2_floor')
                assert floor_id>=0 and c.m.geom_bodyid[floor_id]==0
                assert c.m.geom_type[floor_id]==mujoco.mjtGeom.mjGEOM_BOX
                assert np.all(c.m.geom_size[floor_id,:3]>0)
                if direction=='right':
                    before=[int(c.m.geom_contype[floor_id]),int(c.m.geom_conaffinity[floor_id])]
                    c.m.geom_contype[floor_id]=1; c.m.geom_conaffinity[floor_id]=1
                    mujoco.mj_forward(c.m,c.d)
                    row['floor_variant']=dict(before=before,after=[1,1],scope='independent model; physical support still required')
                row['phase']='REPLAY_GRASP_AND_LIFT'; save()
                g.TASK=task; g.torch.manual_seed(41205); np.random.seed(41205)
                lift=g.run(c,v,model,True); lift.pop('applied_vla',None); lift.pop('language_probes',None); row['lift']=lift; save()
                if not lift['success']:
                    row.update(status='LIFT_FAILED'); save(); continue
                state,meta=cache_lift(c,direction); row['lift_cache']=meta; row['phase']='PLACEMENT'; save()
                for route in ('DIRECT_OR_DIAGONAL','UP_OVER'):
                    g.old.prev.v.clone_state(c.m,state,c.d)
                    start=time.monotonic()
                    print('ROUTE_START',direction,route,flush=True)
                    try:
                        result=place(c,direction,route,start+MAX_SECONDS)
                    except Exception as e:
                        result=dict(route=route,status='FAIL',reason=repr(e),placement_pass=False)
                    result['elapsed_seconds']=time.monotonic()-start
                    row['attempts'].append(result); row['placement_pass']=bool(result['placement_pass']); save()
                    print('ROUTE_RESULT',json.dumps(result),flush=True)
                    if row['placement_pass']: break
                row.update(status='PLACEMENT_PASS' if row['placement_pass'] else 'PLACEMENT_INCOMPLETE',phase='DONE' if row['placement_pass'] else 'BLOCKED')
            except Exception as e:
                row.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
            save()
    finally:
        for renderer in v.renderers.values(): renderer.close()

try:
    save(); main()
    summary['lift_pass_count']=sum(bool(x.get('lift',{}).get('success')) for x in summary['results'])
    summary['placement_pass_count']=sum(bool(x.get('placement_pass')) for x in summary['results'])
    summary['status']='PLACEMENT_PASS' if summary['placement_pass_count']==2 else 'BOUNDED_BATCH_COMPLETE'
except Exception as e:
    summary.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    summary['frozen_unchanged']=all(p.is_file() and sha(p)==digest for p,digest in protected.items()); save(); print(json.dumps(summary,indent=2),flush=True)
    assert summary['frozen_unchanged']
