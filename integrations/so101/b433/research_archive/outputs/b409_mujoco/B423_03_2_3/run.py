"""B423.03.2.3: static 5-DOF pregrasp screening; no dynamics or hardware."""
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
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/('B423_03_2_3_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); OUT.mkdir(parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=dict(stage='B423.03.2.3',status='BLOCKED',physics_steps=0,hardware=False,training=False,episodes=[],scope='static closure and joint margin screening; no dynamics claim')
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
    prior_hash='11e7433184232f0e7b2a2b4d806cac3a71c1a8100076eddb98001cd048195557'
    prior=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_2_1_RESULTS*.zip') if sha(p)==prior_hash),None)
    assert prior is not None,'ROUTE_ARCHIVE_MISSING_OR_HASH_MISMATCH'
    protected[prior]=prior_hash
    with zipfile.ZipFile(prior) as zz:
        assert zz.testzip() is None
        report=json.loads(zz.read('SUMMARY.json'))
        assert report['episodes_with_route']==5 and report['frozen_unchanged']
        routes={ep:json.loads(zz.read(f'EP{ep:02d}_ROUTES.json')) for ep in (0,18,37,56,74)}
        for ep in routes:
            name=f'EP{ep:02d}_REBUILT_STATE.npz'
            (OUT/name).write_bytes(zz.read(name))
    closure_hash='3de19cb53ebf66008548a5c6b3b9fbfb51373f99a05a45af478faa8312bb67e1'
    closure_prior=next((p for folder in (Path.home(),Path.home()/'Downloads') for p in folder.glob('B423_03_2_2_RESULTS*.zip') if sha(p)==closure_hash),None)
    assert closure_prior is not None,'CLOSURE_ARCHIVE_MISSING_OR_HASH_MISMATCH'
    protected[closure_prior]=closure_hash
    with zipfile.ZipFile(closure_prior) as zz:
        assert zz.testzip() is None
        old_summary=json.loads(zz.read('SUMMARY.json'))
        assert old_summary['frozen_unchanged'] and old_summary['episodes'][0]['closure_geometry_pass']==4
        (OUT/'EP00_CLOSURE_SCREEN.json').write_bytes(zz.read('EP00_CLOSURE_SCREEN.json'))
    S['episodes'].append(dict(old_summary['episodes'][0], reused=True))
    for ep in (18,37,56,74):
        snap=OUT/f'EP{ep:02d}_REBUILT_STATE.npz'; protected[snap]=sha(snap)
        live=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'; protected[live]=sha(live)
        with np.load(snap,allow_pickle=False) as nn:
            assert sha(live)==str(nn['model_sha256'].item())
        w=prev.world(ep,snap); m,d=w.m,w.d
        qids=np.array(w.qids); aids=np.array(w.aids)
        initial=d.qpos.copy(); start=initial[qids[:5]].copy()
        jaw=float(next(r for r in report['episodes'] if r['ep']==ep)['planning_jaw_rad']); initial[qids[5]]=jaw; d.qpos[:]=initial; mujoco.mj_forward(m,d)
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
        # Preserve 1 mm clearance for all non-pad/object pairs.
        # Intended pad/object proximity is checked independently by gaps().
        all_pairs=w.pairs
        w.pairs=[(a,b) for a,b in all_pairs if not ((a==oid and b in pads) or (b==oid and a in pads))]
        rows=[]
        for old in routes[ep]:
            if not old['pass_']: continue
            c=old['pregrasp']; q0=np.array(c['q']); direction=np.array(c['direction']); direction/=np.linalg.norm(direction)
            pose(q0,jaw); tip=d.geom_xpos[fid].copy()
            basegap=min(gaps()[:3]); attempts=[]; best=[]
            # Direct signed-distance target with original point and direction regularizers.
            for extra in (-.0015,-.00075,0.,.0005,.001,.0015,.002,.003):
                target=tip+direction*max(0.,basegap+extra)
                for mode in ('POINT','DISTANCE'):
                    def residual(q):
                        pose(q,jaw); f=d.geom_xpos[fid].copy(); vec=d.geom_xpos[mid]-f
                        r=np.r_[f-target,.03*(vec/max(np.linalg.norm(vec),1e-12)-direction),.0002*(q-q0)]
                        if mode=='DISTANCE':
                            r=np.r_[r, 5.*(min(gaps()[:3])-.00015)]
                        return r
                    for reserve in (.005,0.):
                        l,h=lo+reserve,hi-reserve
                        if np.any(l>=h): continue
                        sol=least_squares(residual,np.clip(q0,l,h),bounds=(l,h),max_nfev=100)
                        q=sol.x.copy()
                        n=max(1,int(np.ceil(np.max(np.abs(q-q0))/.002)))
                        approach=True; approach_failure=None
                        for k in range(n+1):
                            pose(q0+(q-q0)*k/n,jaw); gs=gaps()
                            bad=blocked()
                            if not np.isfinite(gs).all() or bad or min(gs)<-.0002 or w.clearance(d)[0]<.001:
                                approach=False
                                approach_failure=dict(sample=k, contacts=bad, min_gap_mm=min(gs)*1000)
                                break
                        pose(q,jaw); g0=gaps(); err=float(np.linalg.norm(d.geom_xpos[fid]-target))
                        axis=d.geom_xpos[mid]-d.geom_xpos[fid]; axis/=max(np.linalg.norm(axis),1e-12)
                        angle=float(np.degrees(np.arccos(np.clip(axis@direction,-1,1))))
                        row=dict(objective=mode,extra_mm=extra*1000,additional_bound_reserve_rad=reserve,actual_margin_rad=float(np.min(np.minimum(q-lo,hi-q))),approach_pass=approach,approach_failure=approach_failure,tip_error_mm=err*1000,axis_error_deg=angle,fixed_gap_mm=min(g0[:3])*1000,sweeps=[])
                        if approach and err<=.004 and angle<=np.degrees(np.arccos(.65)) and -.0002<=min(g0[:3])<=.0005:
                            for end in (jlo,jhi):
                                ns=max(1,int(np.ceil(abs(end-jaw)/.001)))
                                last=None
                                for k in range(ns+1):
                                    g=jaw+(end-jaw)*k/ns; pose(q,g); gs=gaps(); bad=blocked()
                                    fg,mg=min(gs[:3]),min(gs[3:]); reason='SCAN'
                                    if not np.isfinite(gs).all() or bad or min(gs)<-.0002 or w.clearance(d)[0]<.001: reason='REJECT'
                                    elif max(fg,mg)<=.0005: reason='DUAL_NEAR_CONTACT'
                                    last=dict(jaw_rad=float(g),q=q.tolist(),fixed_gap_mm=fg*1000,moving_gap_mm=mg*1000,reason=reason,contacts=bad,samples=k+1,additional_bound_reserve_rad=reserve,actual_margin_rad=float(np.min(np.minimum(q-lo,hi-q))),nonpad_clearance_mm=float(w.clearance(d)[0]*1000),offset_mm=extra*1000)
                                    if reason!='SCAN': break
                                if last['reason']=='SCAN': last['reason']='RANGE_EXHAUSTED'
                                row['sweeps'].append(last)
                                if last['reason']=='DUAL_NEAR_CONTACT': best.append(last)
                        attempts.append(row)
            rows.append(dict(candidate=old['candidate'],pregrasp_path_pass=True,closure_geometry_pass=bool(best),candidates=best,attempts=attempts,pregrasp=old['pregrasp'],route=old['route']))
            print('EP',ep,'C',old['candidate'],'CLOSURE_GEOMETRY',bool(best),flush=True)
        (OUT/f'EP{ep:02d}_CLOSURE_SCREEN.json').write_text(json.dumps(rows,indent=2))
        S['episodes'].append(dict(ep=ep,candidates=len(rows),closure_geometry_pass=sum(r['closure_geometry_pass'] for r in rows),margin_pass=sum(any(c['actual_margin_rad']>=.005-1e-8 for c in r['candidates']) for r in rows)))
    S['status']='CONTACT_DISTANCE_SCREEN_COMPLETE'
    S['episodes_with_closure']=sum(r['closure_geometry_pass']>0 for r in S['episodes'])
    S['episodes_with_margin']=sum(r['margin_pass']>0 for r in S['episodes'])
except Exception as e:
    S['error']=repr(e); S['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    S['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items()); (OUT/'SUMMARY.json').write_text(json.dumps(S,indent=2)); (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    archive=Path.home()/'B423_03_2_3_RESULTS.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.iterdir(): z.write(p,p.name)
    print('STATUS:',S['status'],'FROZEN:',S['frozen_unchanged'],'ARCHIVE:',archive,flush=True)
