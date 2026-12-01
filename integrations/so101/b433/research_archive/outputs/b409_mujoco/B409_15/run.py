#!/usr/bin/env python3
"""B409.15: exact feasible-first candidate selection on derived B409.14 planner.
Only generates new offline simulation scripts; source, XML and EP56 remain unchanged.
"""
import os,sys,hashlib,json,subprocess
from pathlib import Path
assert os.getenv('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.getenv('HARDWARE_APPROVED'),'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd(); base=root/'outputs/b409_mujoco'
source=base/'B409_14/derived_run.py'
scene=base/'B409_4/scene_b409_bin1_physical.xml'
ref=base/'B409_9/EP56/B409_9_EP56.json'
assert all(p.is_file() for p in (source,scene,ref)), 'MISSING_B409_14_OR_REFERENCE'
assert hashlib.sha256(scene.read_bytes()).hexdigest()=='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa','SCENE_MODIFIED'
assert json.loads(ref.read_text()).get('b8_terminal_verified') is True,'EP56_BASELINE_NOT_VERIFIED'
orig_hash=hashlib.sha256(source.read_bytes()).hexdigest()
s=source.read_text()
def once(a,b,tag):
    global s
    n=s.count(a)
    assert n==1,f'{tag}: expected one anchor, found {n}'
    s=s.replace(a,b,1)
once("out = base / 'B409_14'", "out = base / 'B409_15'", 'OUTPUT')
old='''    best=min(candidates,key=lambda x:x['score'])
    best['ok']=(best['fixed_error_mm']<=B13_FIXED_TARGET_TOL_MM
       and best['moving_axis_error_mm']<=B13_MOVING_AXIS_TOL_MM
       and best['orientation_error_mm'] <= 12.0)
    best['reason']='PASS' if best['ok'] else 'NO_FEASIBLE_CANDIDATE_IN_BOUNDED_SEARCH'
    best['candidate_count']=len(candidates)'''
new='''    # A lower weighted score cannot override hard geometric feasibility.
    # Choose from ALL feasible candidates first; otherwise preserve the
    # best diagnostic candidate but do not permit CLOSE or movement to it.
    feasible=[c for c in candidates if
        c['fixed_error_mm'] <= B13_FIXED_TARGET_TOL_MM and
        c['moving_axis_error_mm'] <= B13_MOVING_AXIS_TOL_MM and
        c['orientation_error_mm'] <= 12.0 and
        c['optimizer_success']]
    best=min(feasible if feasible else candidates,key=lambda x:x['score']).copy()
    best['ok']=bool(feasible)
    best['reason']='PASS' if feasible else 'NO_FEASIBLE_CANDIDATE_IN_BOUNDED_SEARCH'
    best['candidate_count']=len(candidates)
    best['feasible_candidate_count']=len(feasible)
    best['best_any_fixed_mm']=min(c['fixed_error_mm'] for c in candidates)
    best['best_any_axis_mm']=min(c['moving_axis_error_mm'] for c in candidates)
    best['best_any_orientation_mm']=min(c['orientation_error_mm'] for c in candidates)'''
once(old,new,'FEASIBLE_FIRST_SELECT')
# Update report filenames and terminal banners without changing any physical control.
s=s.replace('B409_14_EP{ep:02d}', 'B409_15_EP{ep:02d}')
once("'stage':'B409.14'", "'stage':'B409.15'",'STAGE')
once('B409_14_FINAL.json','B409_15_FINAL.json','FINAL_FILE')
once('========== B409.14 FINAL ==========','========== B409.15 FINAL ==========','FINAL_BANNER')
# Never change episode 56; it remains frozen as independently tested reference.
assert 'for ep in (0,18,37,74):' in s
out=base/'B409_15';out.mkdir(parents=True,exist_ok=True)
script=out/'derived_run.py';compile(s,str(script),'exec');script.write_text(s)
print('B409.15 PATCH_BUILD: PASS',flush=True)
print('CHANGE: FEASIBLE_FIRST_CANDIDATE_SELECTION_ONLY',flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; EP56_FROZEN: YES',flush=True)
env=os.environ.copy();env.pop('HARDWARE_APPROVED',None)
res=subprocess.run([sys.executable,'-u',str(script)],cwd=root,env=env)
assert res.returncode==0,f'B409_15_SIMULATION_FAILED_{res.returncode}'
assert hashlib.sha256(source.read_bytes()).hexdigest()==orig_hash,'SOURCE_CHANGED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()=='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa','SCENE_CHANGED'
summary=json.loads((out/'B409_15_FINAL.json').read_text())
print('========== B409.15 CANDIDATE DIAGNOSTICS ==========',flush=True)
for c in summary['new_cases']:
    report=Path(c['report']) if c.get('report') else None
    history=json.loads(report.read_text()).get('b13_plan_history',[]) if report and report.is_file() else []
    print('EP',c['episode'],'PLANS',len(history),'FEASIBLE_PLANS',sum(bool(x.get('ok')) for x in history),'FEASIBLE_CANDIDATES_PER_PLAN',[x.get('feasible_candidate_count') for x in history], 'FINAL_STAGE',c.get('final_stage'),'COMPLETE_PASS',c.get('complete_pass'),flush=True)
print('B409.15 DONE: ACTIVE_SCALE=0.0 NO_HARDWARE',flush=True)
