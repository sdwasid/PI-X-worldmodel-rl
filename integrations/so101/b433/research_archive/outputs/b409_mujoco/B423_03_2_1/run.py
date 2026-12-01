"""B423.03.2.1: static 5-DOF pregrasp screening; no dynamics or hardware."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_03_2_1_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.03.2.1',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='static RRT approach screening only; no closure or dynamics claim')
protected={}
def deny(*a,**k): raise RuntimeError('PHYSICS_STEP_FORBIDDEN')
mujoco.mj_step=deny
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
    right=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_02_4_3_RESULTS*.zip') if sha(p)=='63125cf92dad07d3dd5068d6316e989b6cf8456d931d6007151d9e5d6be135ae'),None)
    assert right is not None,'RIGHT_SUCCESS_ARCHIVE_MISSING'
    protected[right]=sha(right)
    reset_hash='0f85e5c161f57dc72fcff637c898f2e4c68e5b87ff91018d0bfccf1b9082a208'
    archive=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_1_1_RESULTS*.zip') if sha(p)==reset_hash),None)
    assert archive is not None,'RESET_ARCHIVE_MISSING_OR_HASH_MISMATCH'
    protected[archive]=reset_hash
    with zipfile.ZipFile(archive) as zz:
        assert zz.testzip() is None
        report=json.loads(zz.read('SUMMARY.json'))
        assert report['status']=='RESET_BATCH_PASS' and report['pass_count']==5
        for r in report['episodes']:
            data=zz.read(r['state_file'])
            assert hashlib.sha256(data).hexdigest()==r['state_sha256']
            (OUT/r['state_file']).write_bytes(data)
    prior_hash='671bdd86f74ac4038e3f17558a79c0ed0ec6e77e635e2688f5c08ca308245efc'
    prior=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_2_RESULTS*.zip') if sha(p)==prior_hash),None)
    assert prior is not None,'PRIOR_ARCHIVE_MISSING_OR_HASH_MISMATCH'
    protected[prior]=prior_hash
    with zipfile.ZipFile(prior) as zz:
        assert zz.testzip() is None
        prior_candidates={ep:json.loads(zz.read(f'EP{ep}_CANDIDATES.json'))[:8] for ep in (0,18,37,56,74)}
    for ep in (0,18,37,56,74):
        snap=OUT/f'EP{ep:02d}_REBUILT_STATE.npz'
        protected[snap]=sha(snap)
        live=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'
        with np.load(snap,allow_pickle=False) as nn:
            assert sha(live)==str(nn['model_sha256'].item())
        protected[live]=sha(live)
        w=prev.world(ep,snap); m,d=w.m,w.d; qids=np.array(w.qids); aids=np.array(w.aids); vids=np.array([m.jnt_dofadr[j] for j in w.jids])[:5]
        start=d.qpos[qids[:5]].copy(); initial=d.qpos.copy(); jaw=float(d.qpos[qids[5]]); w.start=start.copy(); w.gripper=jaw
        center=d.geom_xpos[w.object_id].copy(); R=d.geom_xmat[w.object_id].reshape(3,3).copy(); w.objp=center.copy(); w.objr=R.copy(); half=m.geom_size[w.object_id,:3].copy(); assert m.geom_type[w.object_id]==mujoco.mjtGeom.mjGEOM_BOX
        fixed=[prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)]
        moving=[prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)]
        assert min(fixed+moving)>=0
        fid=fixed[2]; mid=moving[2]; radius=float(m.geom_size[fid,0]); lo=np.array(w.lo)+.003; hi=np.array(w.hi)-.003
        for i,a in enumerate(aids[:5]):
            if m.actuator_ctrllimited[a]: lo[i]=max(lo[i],m.actuator_ctrlrange[a,0]+.003); hi[i]=min(hi[i],m.actuator_ctrlrange[a,1]-.003)
        assert np.all(lo<hi); w.lo=lo.copy(); w.hi=hi.copy(); w.margin=.001
        # Select an opening from actual tip separation, not a presumed sign.
        j5=w.jids[5]; jl,jh=map(float,m.jnt_range[j5])
        if m.actuator_ctrllimited[aids[5]]:
            jl=max(jl,float(m.actuator_ctrlrange[aids[5],0]))
            jh=min(jh,float(m.actuator_ctrlrange[aids[5],1]))
        parked_jaw=jaw; openings=[]
        for x in np.linspace(jl+.003,jh-.003,17):
            d.qpos[:]=initial; d.qpos[qids[5]]=x; mujoco.mj_forward(m,d)
            openings.append((float(np.linalg.norm(d.geom_xpos[mid]-d.geom_xpos[fid])),float(x)))
        for width,x in sorted(openings,reverse=True):
            safe=True
            for jx in np.linspace(parked_jaw,x,max(2,int(np.ceil(abs(x-parked_jaw)/.008))+1)):
                d.qpos[:]=initial; d.qpos[qids[5]]=jx; mujoco.mj_forward(m,d)
                if prev.bad(w,d) or w.clearance(d)[0]<.001:
                    safe=False; break
            if safe:
                jaw=x; break
        w.gripper=jaw
        initial[qids[5]]=jaw
        d.qpos[:]=initial; mujoco.mj_forward(m,d)
        checks_count=0
        reasons=Counter()
        original_check=w.check
        def check(q,return_geom=False):
            global checks_count
            checks_count+=1
            q=np.asarray(q)
            if q.shape!=(5,) or not np.isfinite(q).all() or np.any(q<lo-1e-9) or np.any(q>hi+1e-9):
                ok,reason=False,'JOINT_RANGE'
            else:
                d.qpos[:]=initial; d.qvel[:]=0
                ok,reason=original_check(q,True)
                mujoco.mj_forward(m,d)
                if ok and prev.bad(w,d): ok,reason=False,'FORBIDDEN_CONTACT'
                if ok and w.clearance(d)[0]<.001: ok,reason=False,'INSUFFICIENT_CLEARANCE'
            reasons[str(reason)]+=1
            return (ok,reason) if return_geom else ok
        w.check=check
        results=[]
        for ci,c in enumerate(prior_candidates[ep],1):
            q=np.asarray(c['q'],dtype=float)
            row=dict(candidate=ci,pregrasp=c,pass_=False)
            before=checks_count
            if abs(c['jaw_rad']-jaw)>1e-8:
                row['reason']='JAW_MISMATCH'
            elif not check(start):
                row['reason']='START_INVALID'
            elif not check(q):
                row['reason']='GOAL_INVALID'
            else:
                route,method=prev.v.planner.rrt_connect(w,start,q,np.random.default_rng(4230321+ep*100+ci),iterations=400,step=.10)
                row['method']=str(method)
                if route is None:
                    row['reason']='NO_ROUTE_WITHIN_BUDGET'
                else:
                    route=np.asarray(route,dtype=float)
                    if route.ndim!=2 or route.shape[1]!=5 or len(route)==0 or not np.isfinite(route).all() or not np.allclose(route[0],start,atol=1e-7,rtol=0) or not np.allclose(route[-1],q,atol=1e-7,rtol=0):
                        row['reason']='ROUTE_CONTRACT'
                    else:
                        minimum=.05; samples=0; failure=None
                        for a,b in zip(route[:-1],route[1:]):
                            n=max(1,int(np.ceil(np.max(np.abs(b-a))/.008)))
                            for k in range(n+1):
                                x=a+(b-a)*k/n
                                ok,why=check(x,True); samples+=1
                                if not ok:
                                    failure=str(why); break
                                minimum=min(minimum,w.clearance(d)[0])
                            if failure: break
                        row.update(validation_samples=samples,min_clearance_mm=minimum*1000,waypoints=len(route))
                        if failure or len(route)<2:
                            row['reason']=failure or 'EMPTY_EDGE'
                        else:
                            row.update(pass_=True,reason='PASS',route=route.tolist())
            row['check_calls']=checks_count-before
            results.append(row)
            print('EP',ep,'C',ci,row['reason'],'CHECKS',row['check_calls'],flush=True)
        (OUT/f'EP{ep:02d}_ROUTES.json').write_text(json.dumps(results,indent=2))
        S['episodes'].append(dict(ep=ep,candidates=len(results),pass_count=sum(r['pass_'] for r in results),check_calls=checks_count,check_reasons=dict(reasons),parked_jaw_rad=parked_jaw,planning_jaw_rad=jaw))
    S['status']='APPROACH_SCREEN_COMPLETE'
    S['episodes_with_route']=sum(r['pass_count']>0 for r in S['episodes'])
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items()); (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2)); (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_03_2_1_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir(): z.write(p,p.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
