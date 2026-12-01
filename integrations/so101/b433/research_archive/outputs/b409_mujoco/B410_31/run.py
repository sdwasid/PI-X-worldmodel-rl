import os, json, types, hashlib, traceback
from pathlib import Path
import numpy as np
import mujoco
assert os.getenv('ACTIVE_SCALE') == '0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B410_31'; O.mkdir(exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
for stage,ep in ((26,18),(30,37)):
    folder=B/f'B410_{stage}'; manifest=json.loads((folder/f'B410_{stage}_FINAL.json').read_text())['sha256']
    for k,h in manifest.items():
        for p in (B/k,folder/f'FROZEN_EP{ep:02d}'/k):
            assert sha(p)==h, f'BASELINE_MISMATCH {p}'; protected[p]=h
source=B/'B409_8/B409_8_EP56_YM2.py'
old=(B/'B410_23/run.py').read_text(); anchor='\npaths=list(v.FROZEN)'; assert old.count(anchor)==1
approach_defs=old.split(anchor)[0]
lift_src=(B/'B410_29/run.py').read_text()
os.environ['B386_EXPECTED_HASH']=sha(B/'B409_4/scene_b409_bin1_physical.xml')
def load_approach(dest):
    a=types.ModuleType('early_approach'); exec(compile(approach_defs,'B410_23_defs','exec'),a.__dict__); a.O=dest; return a
class ReplayDone(Exception): pass

def recover(ep,dest):
    a=load_approach(dest); prefix=f'EP{ep:02d}'
    original=B/'B410_1'/f'{prefix}_STEP90.npz'
    w=a.world(ep,original); m=w.m; w.baseline_pairs=set()
    qids=np.array(w.qids); aids=np.array(w.aids); vids=np.array([m.jnt_dofadr[j] for j in w.jids]); typ=mujoco.mjtState.mjSTATE_INTEGRATION
    trials=[]; candidates=[]; captured={}
    def snapshot(model,data,frame):
        state=np.empty(mujoco.mj_stateSize(model,typ)); mujoco.mj_getState(model,data,state,typ)
        if frame==90:
            with np.load(original) as s:
                errs={k:float(np.max(np.abs(getattr(data,k)-s[k]))) for k in ('qpos','qvel','ctrl')}
            captured.update(errors=errs,model_dims_match=(model.nq,model.nv,model.nu,model.ngeom)==(m.nq,m.nv,m.nu,m.ngeom))
            fields=('geom_size','geom_pos','geom_quat','geom_friction','geom_contype','geom_conaffinity','geom_solref','geom_solimp','body_mass','body_inertia','jnt_range','actuator_gainprm','actuator_biasprm','actuator_ctrlrange','dof_damping','dof_armature')
            captured['model_fields_match']=all(np.array_equal(getattr(model,k),getattr(m,k)) for k in fields) and model.opt.timestep==m.opt.timestep and np.array_equal(model.opt.gravity,m.opt.gravity)
            raise ReplayDone
        if frame not in (0,5,10,20,30,40,50,60,70,80,85): return
        # Preserve the exact integration state; never reset qvel or object pose.
        if state.size!=mujoco.mj_stateSize(m,typ): return
        d=mujoco.MjData(m); mujoco.mj_setState(m,d,state,typ); mujoco.mj_forward(m,d)
        gap,pair=w.clearance(d); contacts=a.bad(w,d)
        row=dict(frame=frame,initial_gap_mm=gap*1000,initial_contacts=contacts,initial_speed=float(np.max(np.abs(d.qvel[vids])))); trials.append(row)
        if contacts or gap<=0 or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all(): row['status']='INITIAL_REJECT'; return
        obj=d.geom_xpos[w.object_id].copy()
        for mode in ('ORIGINAL_CTRL','HOLD_QPOS'):
            t=mujoco.MjData(m); a.v.clone_state(m,d,t)
            target=t.ctrl[aids].copy() if mode=='ORIGINAL_CTRL' else t.qpos[qids].copy()
            if np.any(m.actuator_ctrllimited[aids]&((target<m.actuator_ctrlrange[aids,0])|(target>m.actuator_ctrlrange[aids,1]))): continue
            stable=0; min_gap=gap; reason='TIMEOUT'
            for k in range(200):
                t.ctrl[aids]=target; mujoco.mj_step(m,t); mujoco.mj_forward(m,t)
                if not np.isfinite(t.qpos).all() or not np.isfinite(t.qvel).all(): reason='NONFINITE'; break
                g,p=w.clearance(t); min_gap=min(min_gap,g); bad=a.bad(w,t); drift=float(np.linalg.norm(t.geom_xpos[w.object_id]-obj)); vel=float(np.max(np.abs(t.qvel[vids]))); ov=float(np.linalg.norm(t.cvel[w.object_body][3:]))
                if bad or g<=0 or drift>.008: reason='CONTACT_OR_DRIFT'; break
                stable=stable+1 if g>=.012 and vel<=.03 and ov<=.01 else 0
                if stable>=20:
                    reason='PASS'; st=np.empty(mujoco.mj_stateSize(m,typ)); mujoco.mj_getState(m,t,st,typ)
                    path=dest/f'FRAME{frame:02d}_{mode}.npz'; np.savez_compressed(path,episode=ep,source_frame=frame,qpos=t.qpos,qvel=t.qvel,ctrl=t.ctrl,integration_state=st,object_xyz=t.geom_xpos[w.object_id],clearance_mm=g*1000)
                    candidates.append((g,frame,path)); break
            row[mode]=dict(status=reason,steps=k+1,stable=stable,min_gap_mm=min_gap*1000,final_gap_mm=w.clearance(t)[0]*1000)
    s=source.read_text()
    def patch(x,y):
        nonlocal s
        assert s.count(x)==1, f'REPLAY_ANCHOR {x[:80]}'; s=s.replace(x,y,1)
    patch('indices = np.flatnonzero(eps == 56)',f'indices = np.flatnonzero(eps == {ep})')
    out_line=next(x for x in s.splitlines() if x.startswith('OUT = Path(')); patch(out_line,'OUT = Path('+repr(str(dest/'replay'))+')')
    patch('object_start = d.geom_xpos[object_gid].copy()','capture(m,d,0)\nobject_start = d.geom_xpos[object_gid].copy()')
    patch('    actual = d.qpos[qids].copy()\n    desired = d.ctrl[aids].copy()','    capture(m,d,step+1)\n    actual = d.qpos[qids].copy()\n    desired = d.ctrl[aids].copy()')
    try: exec(compile(s,str(source),'exec'),{'capture':snapshot,'__name__':'__main__'})
    except ReplayDone: pass
    report=dict(replay=captured,trials=trials,accepted=len(candidates)); (dest/'EARLY_STARTS.json').write_text(json.dumps(report,indent=2)); print(prefix,'EARLY_STARTS',json.dumps(report),flush=True)
    assert captured.get('model_dims_match') and captured.get('model_fields_match') and max(captured['errors'].values())<1e-6, 'STEP90_REPLAY_MISMATCH'
    return sorted(candidates,key=lambda x:(-x[0],x[1]))

def approach(ep,path,dest):
    a=load_approach(dest); w=a.world(ep,path)
    start=w.d.qpos[np.array(w.qids[:5])].copy()
    with np.load(B/'B410_27/EP37/H15/EP37_PRECONTACT_STATE.npz') as s: ref=s['goal'].copy()
    a.generate(w,np.array([start,(start+ref)/2,ref]),'CURRENT')
    s=approach_defs[approach_defs.index('def ep18():'):]
    for x,y in [('def ep18():','def approach():'),("('P01','P03')","('CURRENT',)"),("B/f'B410_20/{profile}/EP18_SAFE_START.npz'",'Path('+repr(str(path))+')'),('world(18,',f'world({ep},'),("B/'B410_22'/f'EP18_{profile}_IK.json'","O/f'EP18_{profile}_IK.json'"),('episode=18',f'episode={ep}'),("'EP18_PRECONTACT_STATE.npz'",repr(f'EP{ep:02d}_PRECONTACT_STATE.npz'))]:
        assert x in s,x; s=s.replace(x,y)
    exec(compile(s,'early_approach','exec'),a.__dict__); r=a.approach(); (dest/'APPROACH.json').write_text(json.dumps(r,indent=2)); return r

def lift(ep,dest):
    for force in (1.4,1.2):
        out=dest/f'LIFT_{force}'; out.mkdir(exist_ok=True)
        os.environ.update(FORCE_GOAL=str(force),PRED_HORIZON='8',LIFT_POINTS='360')
        s=lift_src
        for x,y in [("O=B/'B410_29'/os.environ.get('PROFILE','P01')",'O=Path('+repr(str(out))+')'),("snap=B/'B410_27/EP37'/os.environ.get('SNAP_PROFILE','H15')/'EP37_PRECONTACT_STATE.npz'",'snap=Path('+repr(str(dest/f'EP{ep:02d}_PRECONTACT_STATE.npz'))+')'),('prev.world(37,snap)',f'prev.world({ep},snap)')]:
            assert s.count(x)==1,x; s=s.replace(x,y)
        l=types.ModuleType('early_lift'); exec(compile(s,'early_lift','exec'),l.__dict__)
        r=json.loads((out/'B410_29_FINAL.json').read_text())
        if r['lift_pass']: return r
    return r
rows=[]
for ep in (0,74):
    dest=O/f'EP{ep:02d}'; dest.mkdir(exist_ok=True); r=dict(episode=ep,settled=False,approach=False,grasp=False,lift=False,status='FAIL'); rows.append(r)
    try:
        candidates=recover(ep,dest); r['settled']=bool(candidates)
        if not candidates: r['status']='NO_EARLY_SAFE_START'
        for i,(_,frame,path) in enumerate(candidates[:2]):
            sub=dest/f'C{i+1}'; sub.mkdir(exist_ok=True); ar=approach(ep,path,sub)
            if ar['status']!='APPROACH_PASS': continue
            r['approach']=True; lr=lift(ep,sub); r['grasp'] |= lr['grasp_pass']; r['lift'] |= lr['lift_pass']
            if r['lift']: r.update(status='LIFT_PASS',source_frame=frame,profile=sub.name); break
    except Exception as e: r['error']=repr(e); (dest/'ERROR.txt').write_text(traceback.format_exc())
    print('CASE',json.dumps(r),flush=True)
assert all(sha(p)==h for p,h in protected.items()),'BASELINE_CHANGED'
summary=dict(stage='B410.31',episodes=rows,new_lift_pass=sum(r['lift'] for r in rows),frozen='UNMODIFIED',active_scale=0.0,hardware=False)
(O/'B410_31_FINAL.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
