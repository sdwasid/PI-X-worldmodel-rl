import os,json,hashlib,types,traceback
from pathlib import Path
import numpy as np
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B410_27'; O.mkdir(exist_ok=True)
F=B/'B410_26/FROZEN_EP18'
manifest=json.loads((B/'B410_26/B410_26_FINAL.json').read_text())['sha256']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(F/k)==h for k,h in manifest.items()), 'FROZEN_ARCHIVE_MISMATCH'
protected={B/k:h for k,h in manifest.items()}
assert all(sha(p)==h for p,h in protected.items()), 'LIVE_BASELINE_MISMATCH'
def load_defs(path,anchor):
    s=path.read_text(); assert s.count(anchor)==1
    mod=types.ModuleType(path.parent.name); exec(compile(s.split(anchor)[0],str(path),'exec'),mod.__dict__); return mod
sat=load_defs(F/'B410_23/run.py','\npaths=list(v.FROZEN)')
ref=np.load(F/'B410_23/EP18_PRECONTACT_STATE.npz'); refgoal=ref['goal'].copy(); ref.close()
retreat_src=(B/'B410_20/run.py').read_text().split('\nresults = []')[0]
assert 'def run_case(ep):' in retreat_src
approach_src=(F/'B410_23/run.py').read_text().split('\npaths=list(v.FROZEN)')[0]
lift_src=(F/'B410_25/run.py').read_text()
rows=[]
for ep in (0,37,74):
    case={'episode':ep,'status':'FAIL','settled':False,'approach':False,'grasp':False,'lift':False}; rows.append(case)
    dest=O/f'EP{ep:02d}'; dest.mkdir(exist_ok=True)
    try:
        for suffix in ('STEP90.npz','LIVE_MODEL.mjb'):
            assert (B/'B410_1'/f'EP{ep:02d}_{suffix}').is_file(),f'MISSING_{suffix}'
        for horizon in (15,5):
            p=dest/f'H{horizon}'; p.mkdir(exist_ok=True)
            os.environ['COMMIT_HORIZON']=str(horizon)
            r=types.ModuleType('retreat'); exec(compile(retreat_src,'B410_20_defs','exec'),r.__dict__)
            r.OUT=p; r.prev.MarginWorld.clearance=sat.checked_clearance
            result=r.run_case(ep); (p/'RETREAT.json').write_text(json.dumps(result,indent=2)); print(ep,horizon,'RETREAT',result.get('status'),flush=True)
            if not result.get('settled_pass'): continue
            case['settled']=True
            # Reuse successful EP18 joint seed, but recompute IK against this episode's own object pose.
            a=types.ModuleType('approach'); exec(compile(approach_src,'B410_23_defs','exec'),a.__dict__); a.O=p
            w=a.world(ep,p/f'EP{ep:02d}_SAFE_START.npz'); start=w.d.qpos[np.array(w.qids[:5])].copy()
            old=np.array([start,(start+refgoal)/2,refgoal]); a.generate(w,old,'CURRENT')
            # Adapt the validated executor to this episode and the new candidate cache.
            import inspect
            src=approach_src[approach_src.index('def ep18():'):]
            src=src.replace('def ep18():','def approach():').replace("('P01','P03')","('CURRENT',)")
            src=src.replace("B/f'B410_20/{profile}/EP18_SAFE_START.npz'",repr(str(p/f'EP{ep:02d}_SAFE_START.npz'))).replace('world(18,','world('+str(ep)+',')
            src=src.replace("B/'B410_22'/f'EP18_{profile}_IK.json'","O/f'EP18_{profile}_IK.json'")
            src=src.replace('episode=18','episode='+str(ep)).replace("'EP18_PRECONTACT_STATE.npz'",repr(f'EP{ep:02d}_PRECONTACT_STATE.npz'))
            exec(compile(src,'adapted_approach','exec'),a.__dict__)
            result=a.approach(); (p/'APPROACH.json').write_text(json.dumps(result,indent=2)); print(ep,horizon,'APPROACH',result['status'],flush=True)
            if result['status']!='APPROACH_PASS': continue
            case['approach']=True
            # Same force feedback and lift thresholds, separate output and snapshot.
            ls=lift_src.replace("O=B/'B410_25'",'O=Path('+repr(str(p))+')').replace("snap=B/'B410_23/EP18_PRECONTACT_STATE.npz'",'snap=Path('+repr(str(p/f'EP{ep:02d}_PRECONTACT_STATE.npz'))+')').replace('prev.world(18,snap)',f'prev.world({ep},snap)')
            l=types.ModuleType('lift'); exec(compile(ls,'adapted_lift','exec'),l.__dict__)
            result=json.loads((p/'B410_25_FINAL.json').read_text()); case['grasp'] |= result['grasp_pass']; case['lift'] |= result['lift_pass']
            if case['lift']: case['status']='LIFT_PASS'; case['profile']=p.name; break
    except Exception as e:
        case['error']=repr(e); (dest/'ERROR.txt').write_text(traceback.format_exc())
    print('CASE',json.dumps(case),flush=True)
assert all(sha(p)==h for p,h in protected.items()),'BASELINE_CHANGED'
assert all(sha(F/k)==h for k,h in manifest.items()),'ARCHIVE_CHANGED'
summary={'episodes':rows,'new_lift_pass':sum(r['lift'] for r in rows),'frozen':'UNMODIFIED','active_scale':0.0,'hardware':False}
(O/'B410_27_FINAL.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
