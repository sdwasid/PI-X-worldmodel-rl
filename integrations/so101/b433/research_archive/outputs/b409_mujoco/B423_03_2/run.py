"""B423.03.2: static 5-DOF pregrasp screening; no dynamics or hardware."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_03_2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.03.2',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='static pregrasp and virtual open-jaw task endpoint screening; no closure, continuous transport or dynamics claim')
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
        def fk(q):
            d.qpos[:]=initial; d.qpos[qids[:5]]=q; d.qpos[qids[5]]=jaw; d.qvel[:]=0; mujoco.mj_kinematics(m,d)
            p=d.geom_xpos[fid].copy(); vec=d.geom_xpos[mid]-p; return p,vec/max(np.linalg.norm(vec),1e-12),d.geom_xmat[fid].reshape(3,3).copy(),float(np.linalg.norm(vec))
        p0,ax0,R0,_=fk(start)
        rng=np.random.default_rng(423021+ep); seeds=[np.clip(start,lo,hi), (lo+hi)/2]+[np.clip(start+rng.normal(0,.35,5),lo,hi) for _ in range(2)]
        rows=[]; candidates=[]
        for axis in (0,1):
          for side in (-1,1):
            normal=R[:,axis]*side; direction=-normal
            # Matched orientation target: minimal rotation of reference jaw axis.
            target_R=Rotation.align_vectors(direction[None,:],ax0[None,:])[0].as_matrix()@R0
            for height in (-.45,0.,.45):
              for gap in (.003,.006):
                local=np.zeros(3); local[axis]=side*half[axis]; local[2]=height*half[2]
                target=center+R@local+normal*(radius+gap)
                for si,seed in enumerate(seeds):
                  for mode in ('AXIS_5D',):
                    def residual(q):
                        p,a,r,length=fk(q)
                        rot=a-direction if mode=='AXIS_5D' else Rotation.from_matrix(target_R.T@r).as_rotvec()
                        return np.r_[p-target,.03*rot,.4*max(0.,.020-length),.0002*(q-seed)]
                    sol=least_squares(residual,seed,bounds=(lo,hi),max_nfev=75)
                    q=sol.x; p,a,r,length=fk(q); err=float(np.linalg.norm(p-target)); angle=float(np.degrees(np.arccos(np.clip(a@direction,-1,1)))); full=float(np.degrees(Rotation.from_matrix(target_R.T@r).magnitude()))
                    ok,reason=w.check(q,True); mujoco.mj_forward(m,d); clearance,pair=w.clearance(d); bad=prev.bad(w,d)
                    # Explicitly check all fixed spherical pads against object box.
                    gaps=[]
                    for g in fixed:
                        delta=np.abs(R.T@(d.geom_xpos[g]-center))-half
                        gaps.append(float(np.linalg.norm(np.maximum(delta,0))+min(float(max(delta)),0)-m.geom_size[g,0]))
                    if err>.004 or angle>np.degrees(np.arccos(.65)) or length<.020: reason='TASK_GEOMETRY'
                    elif mode=='FULL_6D' and full>19: reason='FULL_ORIENTATION'
                    elif min(gaps)<.001: reason='FIXED_PAD_MARGIN'
                    elif bad: reason='FORBIDDEN_CONTACT'
                    elif clearance<.001: reason='INSUFFICIENT_CLEARANCE'
                    elif ok: reason='PASS'
                    # Numeric 5D task Jacobian in common scaled units (3 position + 2 axis tangents).
                    tangent=np.linalg.svd(direction.reshape(1,3),full_matrices=True)[2][1:]
                    J=np.empty((5,5))
                    for j in range(5):
                        dq=np.zeros(5); dq[j]=1e-5; pp,ap,_,_=fk(q+dq); pm,am,_,_=fk(q-dq)
                        J[:,j]=np.r_[(pp-pm)/2e-5,.03*(tangent@(ap-am))/2e-5]
                    sv=np.linalg.svd(J,compute_uv=False)
                    row=dict(mode=mode,axis=axis,side=side,height=height,gap_mm=gap*1000,seed=si,q=q.tolist(),jaw_rad=jaw,target_m=target.tolist(),direction=direction.tolist(),position_error_mm=err*1000,axis_error_deg=angle,full_orientation_error_deg=full,clearance_mm=clearance*1000,closest_pair=pair,fixed_pad_gap_mm=min(gaps)*1000,joint_margin_rad=float(np.min(np.minimum(q-lo,hi-q))),sigma_min=float(sv[-1]),rank=int(np.sum(sv>1e-5)),reason=str(reason),nfev=int(sol.nfev))
                    rows.append(row)
                    if reason=='PASS': candidates.append(row)
        candidates.sort(key=lambda x:(x['mode']!='AXIS_5D',-x['sigma_min'],-x['joint_margin_rad'],x['position_error_mm']))
        unique=[]
        for r in candidates:
            if r['mode']=='AXIS_5D' and not any(np.linalg.norm(np.array(r['q'])-np.array(t['q']))<.02 for t in unique): unique.append(r)
        report=dict(ep=ep,attempts=len(rows),counts={mode:dict(Counter(r['reason'] for r in rows if r['mode']==mode)) for mode in ('AXIS_5D',)},unique_axis_candidates=len(unique),top_candidates=unique[:12],object_center_m=center.tolist(),object_half_size_m=half.tolist(),initial_arm_rad=start.tolist())
        d.qpos[:]=initial; d.qvel[:]=0; mujoco.mj_forward(m,d)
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
        joint_rows=[]
        for ci,c in enumerate(unique[:8],1):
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
                for mode in ('upright',):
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
            joint_rows.append(row)
            print('EP',ep,'C',ci,'APPROACH',approach_ok,'ENDPOINTS',{k:v['pass_count'] for k,v in results.items()},flush=True)
        (OUT/f'EP{ep}_JOINT_SCREEN.json').write_text(json.dumps(joint_rows,indent=2))
        report['joint_screened']=len(joint_rows)
        report['task_pass_counts']={label:sum(r['straight_approach_pass'] and r['endpoints']['lift']['best'] is not None and r['endpoints'][label]['best'] is not None for r in joint_rows) for label in ('left','right')}
        report['parked_jaw_rad']=parked_jaw
        report['planning_jaw_rad']=jaw
        (OUT/f'EP{ep}_ATTEMPTS.json').write_text(json.dumps(rows,indent=2)); (OUT/f'EP{ep}_CANDIDATES.json').write_text(json.dumps(unique,indent=2)); S['episodes'].append(report); print('EP',ep,json.dumps({k:v for k,v in report.items() if k!='top_candidates'}),flush=True)
    S['status']='TASK_SCREEN_COMPLETE' if len(S['episodes'])==5 else 'TASK_SCREEN_INCOMPLETE'
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items()); (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2)); (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_03_2_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir(): z.write(p,p.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
