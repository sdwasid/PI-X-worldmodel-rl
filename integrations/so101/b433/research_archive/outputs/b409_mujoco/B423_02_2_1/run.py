"""B423.02.2.1: static virtual attachment endpoint screening."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_02_2_1_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.02.2.1',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='virtual rigid attachment endpoint and straight segment screen; no grasp closure, dynamics or placement claim')
protected={}
S['scope']='virtual open-jaw attachment; upright-axis endpoint comparison, not a physical grasp or transport path'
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

    baseline=Path.home()/'B423_02_2_RESULTS.zip'
    assert sha(baseline)=='6a1b765015f4fafd7cdcfc8e9f92d4de6af3d4600ff414e1a0d26c559e59b379', 'BASELINE_HASH'
    protected[baseline]=sha(baseline)
    prior=Path.home()/'B423_02_1_RESULTS.zip'
    assert sha(prior)=='b2303138ec5a7295945db8fd68849104c7a5916846f63765265feb4c7b992d07', 'PRIOR_ARCHIVE_HASH'
    protected[prior]=sha(prior)
    with zipfile.ZipFile(prior) as zz:
        assert zz.testzip() is None
        candidates={ep:json.loads(zz.read(f'EP{ep}_CANDIDATES.json')) for ep in (18,37)}
    assert [len(candidates[e]) for e in (18,37)]==[3,4]
    for ep,rel in [(18,'B410_23/EP18_PRECONTACT_STATE.npz'),(37,'B410_27/EP37/H15/EP37_PRECONTACT_STATE.npz')]:
        snap=B/rel; protected[snap]=sha(snap)
        live=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'; protected[live]=sha(live)
        w=prev.world(ep,snap); m,d=w.m,w.d
        qids=np.array(w.qids); aids=np.array(w.aids)
        initial=d.qpos.copy(); start=initial[qids[:5]].copy()
        jaw=float(initial[qids[5]])
        lo=np.array(w.lo)+.003; hi=np.array(w.hi)-.003
        for i,a in enumerate(aids[:5]):
            if m.actuator_ctrllimited[a]:
                lo[i]=max(lo[i],m.actuator_ctrlrange[a,0]+.003)
                hi[i]=min(hi[i],m.actuator_ctrlrange[a,1]-.003)
        assert np.all(lo<hi)
        w.lo=lo.copy(); w.hi=hi.copy(); w.margin=.001
        w.start=start.copy(); w.gripper=jaw
        oid=w.object_id; ob=w.object_body
        center=d.geom_xpos[oid].copy(); OR=d.geom_xmat[oid].reshape(3,3).copy()
        w.objp=center.copy(); w.objr=OR.copy()
        half=m.geom_size[oid,:3].copy()
        def gid(name):
            i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name); assert i>=0,name; return i
        fid=gid('fixed_jaw_sph_tip3')
        walls=[gid(f'b386_visual_bin{k}_{x}') for k in (1,2) for x in ('left','right','near','far')]
        floors=[gid('b409_bin1_physical_floor'),gid('b386_visual_bin2_floor')]
        walltop=max(float(d.geom_xpos[g,2]+(np.abs(d.geom_xmat[g].reshape(3,3))@m.geom_size[g,:3])[2]) for g in walls)
        cam=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'front_cam'); assert cam>=0
        right=d.cam_xmat[cam].reshape(3,3)[:,0].copy()
        floors.sort(key=lambda g:float(d.geom_xpos[g]@right))
        floorcenters=[d.geom_xpos[g].copy() for g in floors]
        # Body free joint, not geom pose: preserve body-to-geom local transform.
        j=int(m.body_jntadr[ob]); assert m.body_jntnum[ob]==1 and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE
        adr=int(m.jnt_qposadr[j])
        bp=d.xpos[ob].copy(); br=d.xmat[ob].reshape(3,3).copy()
        b_to_g=br.T@(center-bp)
        bgR=br.T@OR
        assert np.all(np.isfinite(initial))
        rows=[]
        for ci,c in enumerate(candidates[ep],1):
            q0=np.array(c['q']); assert np.all(q0>=lo-1e-9) and np.all(q0<=hi+1e-9)
            assert abs(c['jaw_rad']-jaw)<1e-8
            # Restore original state before each candidate.
            d.qpos[:]=initial; d.qvel[:]=0; mujoco.mj_forward(m,d)
            # Straight approach is only a conservative screen, not global planning.
            def approach(q):
                ok,why=w.check(q,True)
                if not ok: return False,str(why)
                bad=prev.bad(w,d)
                return (not bad, 'PASS' if not bad else str(bad))
            n=max(1,int(np.ceil(np.max(np.abs(q0-start))/.008)))
            checks=[approach(start+(q0-start)*k/n) for k in range(n+1)]
            approach_ok=all(x[0] for x in checks)
            d.qpos[:]=initial; d.qpos[qids[:5]]=q0; d.qvel[:]=0; mujoco.mj_forward(m,d)
            F=d.geom_xmat[fid].reshape(3,3).copy(); fp=d.geom_xpos[fid].copy()
            # Virtual attachment retains the pregrasp transform, including open gap.
            relp=F.T@(bp-fp); relR=F.T@br
            def virtual(q,forward=False):
                d.qpos[:]=initial; d.qpos[qids[:5]]=q; d.qpos[qids[5]]=jaw; d.qvel[:]=0
                mujoco.mj_kinematics(m,d)
                r=d.geom_xmat[fid].reshape(3,3).copy()
                pos=d.geom_xpos[fid]+r@relp; rot=r@relR
                quat=Rotation.from_matrix(rot).as_quat()
                d.qpos[adr:adr+3]=pos; d.qpos[adr+3:adr+7]=quat[[3,0,1,2]]
                if forward: mujoco.mj_forward(m,d)
                return pos+rot@b_to_g,rot@bgR
            # All collision-enabled object/world pairs, plus original robot clearance checks.
            worldpairs=[]
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g])!=0: continue
                if (int(m.geom_contype[g])&int(m.geom_conaffinity[oid])) or (int(m.geom_contype[oid])&int(m.geom_conaffinity[g])):
                    worldpairs.append(g)
            def validate(q,target,mode):
                p,R=virtual(q,True)
                err=float(np.linalg.norm(p-target))
                angle=float(np.degrees(Rotation.from_matrix(OR.T@R).magnitude()))
                tilt=float(np.degrees(np.arccos(np.clip(R[:,2]@np.array([0.,0.,1.]),-1.,1.))))
                cl,pair=w.clearance(d)
                world_cl=min((float(mujoco.mj_geomDistance(m,d,oid,g,.05,None)) for g in worldpairs),default=.05)
                bad=prev.bad(w,d)
                object_world_contacts=[]
                for con in d.contact[:d.ncon]:
                    a,b=int(con.geom1),int(con.geom2)
                    if oid in (a,b) and int(m.geom_bodyid[b if a==oid else a])==0:
                        object_world_contacts.append([w.name(a),w.name(b)])
                bottom=float(p[2]-(np.abs(R)@half)[2])
                margin=float(np.min(np.minimum(q-lo,hi-q)))
                reason='PASS'
                if not np.isfinite([err,angle,tilt,cl,world_cl,bottom,margin]).all(): reason='NONFINITE'
                elif err>.004: reason='POSITION'
                elif (angle if mode=='full' else tilt)>20: reason='ORIENTATION'
                elif bad or object_world_contacts: reason='CONTACT'
                elif min(cl,world_cl)<.001: reason='CLEARANCE'
                elif bottom<walltop+.008: reason='WALL_HEIGHT'
                return dict(reason=reason,q=q.tolist(),object_xyz=p.tolist(),error_mm=err*1000,orientation_deg=angle,tilt_deg=tilt,full_orientation_pass=angle<=20,mode=mode,clearance_mm=cl*1000,world_clearance_mm=world_cl*1000,closest_pair=pair,bottom_mm=bottom*1000,margin_rad=margin,contacts=bad+object_world_contacts)
            # A fixed finite budget; endpoint feasibility only, not transport path.
            z=float(walltop+.012+np.linalg.norm(half))
            targets=[np.array([center[0],center[1],z])]
            targets += [np.array([fc[0],fc[1],z]) for fc in floorcenters]
            rng=np.random.default_rng(423022+ep*10+ci)
            results={}
            lift_q=q0.copy()
            for label,target in zip(('lift','left','right'),targets):
                seeds=[lift_q.copy(),q0.copy(),(lo+hi)/2,np.clip(q0+rng.normal(0,.25,5),lo,hi)]
                trials=[]
                for mode in ('full','upright'):
                    for weight in (.008,.025):
                        for seed in seeds:
                            def residual(q):
                                p,R=virtual(q)
                                rotres=Rotation.from_matrix(OR.T@R).as_rotvec() if mode=='full' else R[:,2]-np.array([0.,0.,1.])
                                return np.r_[p-target,weight*rotres,.0002*(q-seed)]
                            sol=least_squares(residual,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=100)
                            trial=validate(sol.x,target,mode)
                            trial.update(weight=weight,nfev=int(sol.nfev))
                            trials.append(trial)
                passing=[r for r in trials if r['reason']=='PASS' and r['mode']=='upright']
                passing.sort(key=lambda r:(-r['margin_rad'],r['error_mm'],r['orientation_deg']))
                best=passing[0] if passing else None
                if label=='lift' and best: lift_q=np.array(best['q'])
                results[label]=dict(target_m=target.tolist(),pass_count=len(passing),full_pass_count=sum(r['reason']=='PASS' and r['mode']=='full' for r in trials),best=best,trials=trials)
            row=dict(candidate=ci,pregrasp=c,straight_approach_pass=approach_ok,approach_samples=n+1,approach_first_failure=next((x[1] for x in checks if not x[0]),None),endpoints=results,all_endpoint_pass=all(r['best'] is not None for r in results.values()))
            rows.append(row)
            print('EP',ep,'C',ci,'APPROACH',approach_ok,'ENDPOINTS',{k:v['pass_count'] for k,v in results.items()},flush=True)
        (OUT/f'EP{ep}_JOINT_SCREEN.json').write_text(json.dumps(rows,indent=2))
        S['episodes'].append(dict(ep=ep,candidates=len(rows),straight_approach_pass=sum(r['straight_approach_pass'] for r in rows),all_endpoint_pass=sum(r['all_endpoint_pass'] for r in rows),joint_screen_pass=sum(r['all_endpoint_pass'] and r['straight_approach_pass'] for r in rows)))
    S['status']='JOINT_SCREEN_COMPLETE'
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items())
    (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_02_2_1_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zz:
        for f in OUT.iterdir(): zz.write(f,f.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
