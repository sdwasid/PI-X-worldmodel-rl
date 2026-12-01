"""Simulation-only language-routed geometric placement after guarded hybrid lift."""
import os, json, hashlib, traceback, types
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/'B412_08'; OUT.mkdir(parents=True,exist_ok=True)
p=B/'B412_04/run.py'; source=p.read_text(); anchor='\nv=None\n'; assert source.count(anchor)==1
prefix=source.split(anchor)[0]; assert prefix.count('\nsave()\n')==1
prefix=prefix.replace('\nsave()\n','\n',1)
g=types.ModuleType('b41204_defs'); exec(compile(prefix,str(p),'exec'),g.__dict__)
prior=json.loads((B/'B412_04/B412_04_FINAL.json').read_text()); assert prior['status']=='LANGUAGE_CONTRAST_PASS'
protected=dict(g.old.protected)
for p in (B/'B412_04/B412_04_FINAL.json',B/'B412_04/run.py',g.MODEL): protected[p]=g.old.sha(p)
summary=dict(stage='B412.08',status='STARTED',scope='guarded hybrid lift then explicit language-to-bin routing and geometric placement controller; not autonomous VLA placement',active_scale=0.,hardware=False,results=[])
def save():
    p=OUT/'B412_08_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
def place(c,direction):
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
    trace=[]; row=dict(bin_index=bin_index,target_xy=center[:2].tolist(),camera_right_axis=right.tolist(),placement_pass=False,phase='TRANSFER',max_slip_mm=0.)
    def valid(data,phase):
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
        if phase in ('TRANSFER','LOWER'):
            if min(f)<.8: return reject('LOW_FORCE')
            if not opp: return reject('NORMALS')
            if slip>5: return reject('LOCAL_SLIP')
        return True,f,slip
    def step(target,phase):
        nonlocal jaw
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
                    cost+=sum((x-2.0)**2 for x in f)+.2*(f[0]-f[1])**2+.1*slip**2
                if ok and (best is None or cost<best[0]): best=(cost,t)
            if best is not None: break
        if best is None: raise RuntimeError('NO_SAFE_TRANSFER_ACTION')
        clone(m,d,trial); c.advance(trial,best[1]); ok,f,slip=valid(trial,phase); assert ok
        clone(m,trial,d); jaw=float(best[1][5]); row['max_slip_mm']=max(row['max_slip_mm'],slip)
        _,world_slip=slips(d)
        row['max_world_relative_change_mm']=max(row.get('max_world_relative_change_mm',0.),world_slip)
        trace.append(dict(phase=phase,object_xyz=d.geom_xpos[c.obj].tolist(),force_N=f,slip_mm=slip,world_relative_change_mm=world_slip,target=best[1].tolist(),arm_fraction=fraction))
    def move(goal,phase):
        start=d.geom_xpos[w.fid].copy(); n=max(1,int(np.ceil(np.linalg.norm(goal-start)/.0005)))
        for idx in range(1,n+1):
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
        move(pos+np.array([0.,0.,extra]),'TRANSFER')
        goal=d.geom_xpos[w.fid].copy(); goal[:2]+=center[:2]-d.geom_xpos[c.obj,:2]; move(goal,'TRANSFER')
        row['phase']='LOWER'; goal=d.geom_xpos[w.fid].copy(); goal[2]+=center[2]+extent(d,goal_id)[2]+extent(d,c.obj)[2]-.001-d.geom_xpos[c.obj,2]; move(goal,'LOWER')
        assert goal_id in supports(d) and inside(d),'NO_TARGET_SUPPORT'
        row['phase']='RELEASE'; arm=d.ctrl[c.a].copy(); stable=0
        for i in range(800):
            arm[5]=np.clip(arm[5]-sign*.0005,c.lo[5],c.hi[5]); clone(m,d,trial); c.advance(trial,arm)
            ok,f,_=valid(trial,'RELEASE'); assert ok,'RELEASE_UNSAFE'; clone(m,trial,d)
            supported=goal_id in supports(d) and inside(d); speed=float(np.linalg.norm(d.cvel[w.object_body][3:])); stable=stable+1 if supported and max(f)<.05 and speed<.01 else 0
            trace.append(dict(phase='RELEASE',object_xyz=d.geom_xpos[c.obj].tolist(),force_N=f,speed=speed,target=arm.tolist()))
            if stable>=40: break
        row['placement_pass']=stable>=40; row['stable_release_steps']=stable; row['status']='PLACEMENT_PASS' if row['placement_pass'] else 'RELEASE_TIMEOUT'
    except Exception as e: row.update(status='FAIL',reason=str(e))
    row['prediction_rejections']=dict(rejects); row['final_object_xyz']=d.geom_xpos[c.obj].tolist(); row['final_inside']=inside(d); row['steps']=len(trace); (OUT/f'EP{c.ep}_{direction}_placement_trace.json').write_text(json.dumps(trace)); return row
v=None
try:
    model=g.h.PPO.load(str(g.MODEL),device='cpu'); v=g.Vision(); v.load_vla()
    # First validate both language routes on EP18; bounded scope, no training.
    for direction in ('right','left'):
        c=g.old.Case(18)
        floor_fix=None
        if direction=='right':
            i=mujoco.mj_name2id(c.m,mujoco.mjtObj.mjOBJ_GEOM,'b386_visual_bin2_floor')
            assert i>=0 and int(c.m.geom_bodyid[i])==0
            assert int(c.m.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_BOX)
            assert np.all(c.m.geom_size[i,:3]>0)
            before=[int(c.m.geom_contype[i]),int(c.m.geom_conaffinity[i])]
            c.m.geom_contype[i]=1
            c.m.geom_conaffinity[i]=1
            # Static BVH may have been compiled without the visual floor.
            # Do not bypass real contact acceptance; verify support in place().
            mujoco.mj_forward(c.m,c.d)
            floor_fix=dict(geom='b386_visual_bin2_floor',before=before,after=[1,1],size_m=c.m.geom_size[i,:3].tolist(),scope='in-memory variant before lift')
            print('FLOOR_VARIANT',json.dumps(floor_fix),flush=True)
        g.TASK=f'Pick up the object and place it on the {direction}.'; g.torch.manual_seed(41205); np.random.seed(41205)
        lift=g.run(c,v,model,True); lift.pop('applied_vla',None); lift.pop('language_probes',None)
        row=dict(episode_id=18,direction=direction,lift=lift,floor_variant=floor_fix); summary['results'].append(row); save()
        if lift['success']: row.update(place(c,direction))
        else: row.update(status='LIFT_FAILED',placement_pass=False)
        print('PLACEMENT_RESULT',json.dumps(row),flush=True); save()
    summary['placement_pass_count']=sum(r.get('placement_pass',False) for r in summary['results']); summary['status']='PLACEMENT_PASS' if summary['placement_pass_count']==2 else 'PLACEMENT_INCOMPLETE'
except Exception as e: summary.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary['frozen_unchanged']=all(g.old.sha(p)==digest for p,digest in protected.items()); save(); print(json.dumps(summary,indent=2),flush=True); assert summary['frozen_unchanged']
