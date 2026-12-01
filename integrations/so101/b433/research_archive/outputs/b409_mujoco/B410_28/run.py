import os,json,hashlib,types
from pathlib import Path
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B410_28'; O.mkdir(exist_ok=True)
F=B/'B410_26/FROZEN_EP18'
manifest=json.loads((B/'B410_26/B410_26_FINAL.json').read_text())['sha256']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    assert all(sha(F/k)==h and sha(B/k)==h for k,h in manifest.items()), 'BASELINE_MISMATCH'
verify()
source=(F/'B410_25/run.py').read_text()
def patch(s,old,new):
    assert s.count(old)==1, ('ANCHOR_MISMATCH',old)
    return s.replace(old,new,1)
rows=[]
for profile in ('H5','H15'):
    for label,force,inc,weight in [('A',1.4,.00025,.035),('B',1.8,.00025,.055),('C',1.6,.000125,.055)]:
        dest=O/profile/label; dest.mkdir(parents=True,exist_ok=True)
        snap=B/'B410_27/EP37'/profile/'EP37_PRECONTACT_STATE.npz'
        assert snap.is_file()
        s=source
        for old,new in [("O=B/'B410_25'",f'O=Path({str(dest)!r})'),("snap=B/'B410_23/EP18_PRECONTACT_STATE.npz'",f'snap=Path({str(snap)!r})'),('prev.world(18,snap)','prev.world(37,snap)'),('for h in np.linspace(.0005,.060,120):',f'for h in np.linspace({inc},.060,{round(.060/inc)}):'),('.012*(fk.geom_xmat[w.fid]-rot)',f'{weight}*(fk.geom_xmat[w.fid]-rot)'),('for rate,force_goal in ((.0005,1.2),(.0005,1.6),(.0005,2.0)):',f'for rate,force_goal in ((.0005,{force}),):')]:
            s=patch(s,old,new)
        s=patch(s,'            target[:5]=q\n            for j in range(60):', '''            # Pause before upward motion until both pads have a force reserve.
            for j in range(100):
                f,op,_,bad=metrics(d)
                if min(f)>=max(1.0,force_goal*.85) and max(f)<=4.0 and op: break
                if not regulate(): raise RuntimeError('PRELIFT_CONTACT_LOST')
                slip=max(slip,float(np.linalg.norm(d.geom_xpos[obj]-d.geom_xpos[w.fid]-ref)))
                if slip>.005: raise RuntimeError('SLIP_LIMIT')
            else: raise RuntimeError('FORCE_RESERVE_TIMEOUT')
            target[:5]=q
            for j in range(100):''')
        s=patch(s,'                if np.max(np.abs(d.qpos[qids[:5]]-q))<.004: break','                if j>=4 and np.max(np.abs(d.qpos[qids[:5]]-q))<.0015: break')
        # Keep all existing collision, force, slip, and rise thresholds.
        (dest/'executed.py').write_text(s)
        mod=types.ModuleType('lift'); exec(compile(s,str(dest/'executed.py'),'exec'),mod.__dict__)
        data=json.loads((dest/'B410_25_FINAL.json').read_text()); row=dict(profile=profile,variant=label,**data['results'][0]); rows.append(row)
        verify()
        if row['lift']: break
    if rows[-1]['lift']: break
summary=dict(episode=37,results=rows,grasp_pass=any(r['grasp'] for r in rows),lift_pass=any(r['lift'] for r in rows),frozen='UNMODIFIED',active_scale=0.0,hardware=False)
(O/'B410_28_FINAL.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
