#!/usr/bin/env python3
"""B409.14: offline constrained-IK multi-start recovery, no hardware actions.
Generate fresh B13-derived scripts without changing source, scene or EP56 baseline.
"""
import os,sys,json,re,hashlib,subprocess,math
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE_MUST_BE_0.0'
assert not os.environ.get('HARDWARE_APPROVED'),'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd(); base=root/'outputs/b409_mujoco'; out=base/'B409_14';out.mkdir(parents=True,exist_ok=True)
source=base/'B409_13/run.py'
assert source.is_file(),f'B409_13_RUN_MISSING: {source}'
scene=base/'B409_4/scene_b409_bin1_physical.xml'
ref=base/'B409_9/EP56/B409_9_EP56.json'
expected='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert scene.is_file() and hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'SCENE_HASH_MISMATCH'
assert ref.is_file() and json.loads(ref.read_text()).get('b8_terminal_verified') is True,'EP56_REFERENCE_INVALID'
sh=hashlib.sha256(source.read_bytes()).hexdigest();raw=source.read_text()

def replace1(s,a,b,name):
    assert s.count(a)==1,f'{name}:EXPECTED_1_FOUND_{s.count(a)}'
    return s.replace(a,b,1)

raw=replace1(raw,"out = base / 'B409_13'","out = base / 'B409_14'",'OUTPUT_DIR')
raw=replace1(raw,"B13_ARM_TRUST_RAD = 0.80","B13_ARM_TRUST_RAD = 1.40",'IK_TRUST_ONLY')
# Wider search only applies to offline IK trial bounds; actual arm step remains capped at 0.02rad.
raw=replace1(raw,"B13_MAX_REPLANS = 5","B13_MAX_REPLANS = 5",'NOOP') if False else raw
# Add seed near learned ACT contact window and deterministic large local seed candidates.
old='''    seeds=[x0]
    # Only local, bounded perturbations: never jump to remote IK branches.
    for i in (0,1,3):
        for delta in (-0.12,0.12):
            seed=x0.copy();seed[i]=np.clip(seed[i]+delta,lo[i]+1e-7,hi[i]-1e-7)
            seeds.append(seed)
'''
new='''    seeds=[x0]
    # Contact-window seed is used ONLY for offline IK; real movement is still
    # bounded by the original 0.02 rad/control-step and full MuJoCo physics.
    try:
        demo=np.asarray(act_to_mujoco(states[122],m),dtype=float)[:5]
        seeds.append(np.clip(demo,lo+1e-7,hi-1e-7))
    except (IndexError,KeyError,ValueError):
        pass
    for i in range(5):
        for delta in (-0.45,0.45):
            seed=x0.copy();seed[i]=np.clip(seed[i]+delta,lo[i]+1e-7,hi[i]-1e-7)
            seeds.append(seed)
    for i,j in ((0,1),(1,3),(0,3)):
        for sign in (-1,1):
            seed=x0.copy(); seed[i]=np.clip(seed[i]+sign*0.45,lo[i]+1e-7,hi[i]-1e-7)
            seed[j]=np.clip(seed[j]-sign*0.45,lo[j]+1e-7,hi[j]-1e-7)
            seeds.append(seed)
'''
raw=replace1(raw,old,new,'IK_SEEDS')
raw=replace1(raw,'max_nfev=100,','max_nfev=180,','IK_BUDGET')
# Return diagnostic best even when no feasible candidate and do not misreport local min as unreachable.
raw=replace1(raw,"best['reason']='PASS' if best['ok'] else 'NO_GEOMETRY_FEASIBLE_ARM_ONLY_IK'",
    "best['reason']='PASS' if best['ok'] else 'NO_FEASIBLE_CANDIDATE_IN_BOUNDED_SEARCH'\n    best['candidate_count']=len(candidates)", 'DIAGNOSTIC')
# Validate the *current* geometry before keeping a prior valid target after failed replan.
old='''                else:
                    b13_last_plan_status=candidate['reason']
                    b13_target=None
            if b13_target is None:
'''
new='''                else:
                    b13_last_plan_status=candidate['reason']
                    # Never silently discard a previously feasible target. Keep
                    # it ONLY when currently evaluated, measured geometry is
                    # already within the strict B13 entry region. Otherwise
                    # stop safely: stale targets must not initiate closure.
                    if b13_target is not None and b13_geometry_good(g):
                        b13_last_plan_status='RETAIN_PREVIOUS_VERIFIED_GEOMETRY'
                    else:
                        b13_target=None
            if b13_target is None:
'''
raw=replace1(raw,old,new,'SAFE_REPLAN_FALLBACK')
# Log detailed IK feasibility fields, not just binary outcome.
raw=replace1(raw,"'joint_change_rad':candidate.get('joint_change_rad')}),flush=True)",
"'joint_change_rad':candidate.get('joint_change_rad'),\n                    'candidate_count':candidate.get('candidate_count'),\n                    'current_geometry_fixed_mm':g['fixed_error_mm'],\n                    'current_geometry_moving_axis_mm':g['moving_axis_error_mm']}),flush=True)",'PLAN_LOG')
# Update stage and filename only for fresh batch outputs.
raw=replace1(raw,"'stage':'B409.13'","'stage':'B409.14'",'STAGE')
raw=replace1(raw,"B409_13_FINAL.json","B409_14_FINAL.json",'SUMMARY')
raw=replace1(raw,"========== B409.13 FINAL ==========","========== B409.14 FINAL ==========",'PRINT')
raw=replace1(raw,"target=out/f'EP{ep:02d}';target.mkdir(parents=True,exist_ok=True)",
"target=out/f'EP{ep:02d}';target.mkdir(parents=True,exist_ok=True)",'NOOP2') if False else raw
raw=raw.replace('B409_13_EP{ep:02d}', 'B409_14_EP{ep:02d}')
# No source/scene changes: B13 original hash is checked by inner orchestration.
compile(raw,'B409_14_DERIVED_RUN.py','exec')
newfile=out/'derived_run.py';newfile.write_text(raw)
print('B409.14 BUILT: PASS',flush=True)
print('SEARCH_TRUST_RAD: 1.40 (IK SEARCH ONLY)',flush=True)
print('REAL_MOTION_STEP_RAD: 0.020 (UNCHANGED)',flush=True)
print('EP56: FROZEN BASELINE',flush=True)
print('SOURCE_SHA256:',sh,flush=True)
print('RUNNING FOUR OFFLINE EPISODES...',flush=True)
p=subprocess.run([sys.executable,'-u',str(newfile)],cwd=root,env=os.environ.copy())
assert p.returncode==0,f'B409_14_BATCH_FAILED: {p.returncode}'
assert hashlib.sha256(source.read_bytes()).hexdigest()==sh,'SOURCE_CHANGED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'XML_CHANGED'
summary=json.loads((out/'B409_14_FINAL.json').read_text())
print('========== B409.14 ROOT CAUSE DETAIL ==========',flush=True)
for case in summary['new_cases']:
    rp=case.get('report')
    plans=json.loads(Path(rp).read_text()).get('b13_plan_history',[]) if rp and Path(rp).is_file() else []
    last=plans[-1] if plans else {}
    print('EP',case['episode'],'PASS',case.get('complete_pass'),
        'FEASIBLE',case.get('plan_feasible_count'),
        'BEST_FIXED_MM',round(last.get('fixed_error_mm',float('nan')),2),
        'BEST_AXIS_MM',round(last.get('moving_axis_error_mm',float('nan')),2),
        'BEST_ORIENTATION_MM',round(last.get('orientation_error_mm',float('nan')),2),
        'JOINT_DELTA_RAD',round(last.get('joint_change_rad',float('nan')),3),
        'REASON',case.get('failure_reason'),flush=True)
print('SCENE_UNCHANGED: YES; ORIGINAL_SOURCE_UNCHANGED: YES; ACTIVE_SCALE: 0.0; NO_HARDWARE',flush=True)
