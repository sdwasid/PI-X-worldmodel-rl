"""B423.02.3.2: static virtual attachment endpoint screening."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_02_3_2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.02.3.2',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='virtual rigid attachment endpoint and straight segment screen; no grasp closure, dynamics or placement claim')
protected={}
S['scope']='static fixed-object jaw closure geometry; no physical grasp, forces or transport claim'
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

    previous=Path.home()/'B423_02_3_1_RESULTS.zip'
    assert sha(previous)=='43b2d1a03fd96522015ef4390cfb199a2251259b80e1105e7aa5b6299d5e0a85', 'PREVIOUS_CLOSURE_ARCHIVE_HASH'
    protected[previous]=sha(previous)
    with zipfile.ZipFile(previous) as zz:
        assert zz.testzip() is None
    S['previous_closure_archive_verified']=True
    prior=Path.home()/'B423_02_2_1_RESULTS.zip'
    assert sha(prior)=='6eb42d3e23d8e1ee08d4650cdf1b881e9ff7da97f874f38e74b439e215400848', 'PRIOR_ARCHIVE_HASH'
    protected[prior]=sha(prior)
    with zipfile.ZipFile(prior) as zz:
        assert zz.testzip() is None
        candidates={ep:json.loads(zz.read(f'EP{ep}_JOINT_SCREEN.json')) for ep in (18,37)}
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
        fixed=[gid(f'fixed_jaw_sph_tip{i}') for i in (1,2,3)]
        moving=[gid(f'moving_jaw_sph_tip{i}') for i in (1,2,3)]
        pads=set(fixed+moving)
        mid=moving[-1]
        jlo,jhi=map(float,m.jnt_range[w.jids[5]])
        if m.actuator_ctrllimited[aids[5]]:
            jlo=max(jlo,float(m.actuator_ctrlrange[aids[5],0]))
            jhi=min(jhi,float(m.actuator_ctrlrange[aids[5],1]))
        assert jlo<=jaw<=jhi and jlo<jhi
        def pose(q,g):
            d.qpos[:]=initial; d.qpos[qids[:5]]=q; d.qpos[qids[5]]=g; d.qvel[:]=0
            mujoco.mj_forward(m,d)
        def gaps():
            return [float(mujoco.mj_geomDistance(m,d,k,oid,.1,None)) for k in fixed+moving]
        def blocked():
            result=[]
            for con in d.contact[:d.ncon]:
                a,b=int(con.geom1),int(con.geom2)
                x,y=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
                if ob in (x,y):
                    other=b if x==ob else a
                    reject=int(m.geom_bodyid[other]) not in (0,ob) and other not in pads
                elif (x==0)!=(y==0): reject=(min(a,b),max(a,b)) not in w.baseline_pairs
                else: reject=x!=y
                if reject: result.append([w.name(a),w.name(b)])
            return result
        rows=[]
        for old in candidates[ep]:
            c=old['pregrasp']; q0=np.array(c['q']); direction=np.array(c['direction']); direction/=np.linalg.norm(direction)
            pose(q0,jaw); tip=d.geom_xpos[fid].copy()
            basegap=min(gaps()[:3]); attempts=[]; best=[]
            # Move the fixed finger towards the object using short IK increments.
            # Every intermediate pose is checked with object held at its original pose.
            for extra in (-.0015,-.001,-.00075,-.0005,-.00025,0.,.00025,.0005,.001):
                target=tip+direction*max(0.,basegap+extra)
                def residual(q):
                    pose(q,jaw); f=d.geom_xpos[fid].copy(); vec=d.geom_xpos[mid]-f
                    return np.r_[f-target,.03*(vec/max(np.linalg.norm(vec),1e-12)-direction),.0002*(q-q0)]
                sol=least_squares(residual,q0,bounds=(lo,hi),max_nfev=100); q=sol.x
                n=max(1,int(np.ceil(np.max(np.abs(q-q0))/.002)))
                approach=True; approach_failure=None
                for k in range(n+1):
                    pose(q0+(q-q0)*k/n,jaw); gs=gaps()
                    bad=blocked()
                    if not np.isfinite(gs).all() or bad or min(gs)<-.0002:
                        approach=False
                        approach_failure=dict(sample=k, contacts=bad, min_gap_mm=min(gs)*1000)
                        break
                pose(q,jaw); g0=gaps(); err=float(np.linalg.norm(d.geom_xpos[fid]-target))
                axis=d.geom_xpos[mid]-d.geom_xpos[fid]; axis/=max(np.linalg.norm(axis),1e-12)
                angle=float(np.degrees(np.arccos(np.clip(axis@direction,-1,1))))
                row=dict(extra_mm=extra*1000,approach_pass=approach,approach_failure=approach_failure,tip_error_mm=err*1000,axis_error_deg=angle,fixed_gap_mm=min(g0[:3])*1000,sweeps=[])
                if approach and err<=.004 and angle<=np.degrees(np.arccos(.65)) and -.0002<=min(g0[:3])<=.0005:
                    for end in (jlo,jhi):
                        ns=max(1,int(np.ceil(abs(end-jaw)/.001)))
                        last=None
                        for k in range(ns+1):
                            g=jaw+(end-jaw)*k/ns; pose(q,g); gs=gaps(); bad=blocked()
                            fg,mg=min(gs[:3]),min(gs[3:]); reason='SCAN'
                            if not np.isfinite(gs).all() or bad or min(gs)<-.0002: reason='REJECT'
                            elif max(fg,mg)<=.0005: reason='DUAL_NEAR_CONTACT'
                            last=dict(jaw_rad=float(g),q=q.tolist(),fixed_gap_mm=fg*1000,moving_gap_mm=mg*1000,reason=reason,contacts=bad,samples=k+1)
                            if reason!='SCAN': break
                        row['sweeps'].append(last)
                        if last['reason']=='DUAL_NEAR_CONTACT': best.append(last)
                attempts.append(row)
            rows.append(dict(candidate=old['candidate'],prior_joint_screen_pass=bool(old['straight_approach_pass'] and old['all_endpoint_pass']),pregrasp_path_pass=old['straight_approach_pass'],closure_geometry_pass=bool(best) and old['straight_approach_pass'],candidates=best,attempts=attempts))
            print('EP',ep,'C',old['candidate'],'CLOSURE_GEOMETRY',bool(best) and old['straight_approach_pass'],flush=True)
        (OUT/f'EP{ep}_CLOSURE_SCREEN.json').write_text(json.dumps(rows,indent=2))
        S['episodes'].append(dict(ep=ep,candidates=len(rows),closure_geometry_pass=sum(r['closure_geometry_pass'] for r in rows),prior_joint_and_closure_pass=sum(r['closure_geometry_pass'] and r['prior_joint_screen_pass'] for r in rows)))
    S['status']='SIGNED_OFFSET_SCREEN_COMPLETE'
    S['joint_and_closure_gate']=all(r['prior_joint_and_closure_pass']>=1 for r in S['episodes'])
    S['ep37_joint_and_closure_gate']=next(r['prior_joint_and_closure_pass'] for r in S['episodes'] if r['ep']==37)>=1
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items())
    (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_02_3_2_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zz:
        for f in OUT.iterdir(): zz.write(f,f.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
