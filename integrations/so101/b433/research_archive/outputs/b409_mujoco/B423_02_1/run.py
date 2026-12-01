"""B423.02.1: static 5-DOF pregrasp screening; no dynamics or hardware."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_02_1_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.02.1',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='static pregrasp candidate screening; simulator object pose oracle; no grasp closure or placement feasibility claim')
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
    for ep,rel in [(18,'B410_23/EP18_PRECONTACT_STATE.npz'),(37,'B410_27/EP37/H15/EP37_PRECONTACT_STATE.npz')]:
        snap=B/rel; protected[snap]=sha(snap); live=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'; protected[live]=sha(live)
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
                  for mode in ('AXIS_5D','FULL_6D'):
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
        report=dict(ep=ep,attempts=len(rows),counts={mode:dict(Counter(r['reason'] for r in rows if r['mode']==mode)) for mode in ('AXIS_5D','FULL_6D')},unique_axis_candidates=len(unique),top_candidates=unique[:12],object_center_m=center.tolist(),object_half_size_m=half.tolist(),initial_arm_rad=start.tolist())
        (OUT/f'EP{ep}_ATTEMPTS.json').write_text(json.dumps(rows,indent=2)); (OUT/f'EP{ep}_CANDIDATES.json').write_text(json.dumps(unique,indent=2)); S['episodes'].append(report); print('EP',ep,json.dumps({k:v for k,v in report.items() if k!='top_candidates'}),flush=True)
    S['status']='PREGRASP_SCREEN_COMPLETE' if all(r['unique_axis_candidates']>0 for r in S['episodes']) else 'PREGRASP_SCREEN_INCOMPLETE'
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items()); (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2)); (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_02_1_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir(): z.write(p,p.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
