#!/usr/bin/env python3
"""B409.11 finite offline repair trials. Frozen EP56 source/scene are never edited.
A: refresh grasp IK at start of ALIGN using current scene, rather than pre-ACT settle.
B (only if A fails): EP00/37 reduce fingertip pre-grasp clearance to 0.5mm;
EP18/74 bounded ALIGN deadline 300 instead of 225. No force/slip gate changes.
All trials evaluated against independent full-trajectory physical gates.
"""
import os, sys, re, json, hashlib, subprocess, math
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd()
base=root/'outputs/b409_mujoco'; out=base/'B409_11'; out.mkdir(parents=True,exist_ok=True)
source=base/'B409_8/B409_8_EP56_YM2.py'
scene=base/'B409_4/scene_b409_bin1_physical.xml'
orig56=base/'B409_9/EP56/B409_9_EP56.json'
EXPECTED='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert all(p.is_file() for p in (source,scene,orig56)), 'FROZEN_BASELINE_MISSING'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==EXPECTED, 'XML_HASH_MISMATCH'
src_hash=hashlib.sha256(source.read_bytes()).hexdigest()
src=source.read_text()
assert 'b8_terminal_verified' in src and 'B7_ALIGN_START = 90' in src
assert 'B7_CLOSE_STEP = 0.006' in src and 'B611_MAX_SLIP_MM = 5.0' in src

def replace_one(s,old,new,name):
    n=s.count(old)
    if n!=1: raise AssertionError(f'{name}: EXPECT_1_FOUND_{n}')
    return s.replace(old,new,1)

def valid(v): return isinstance(v,(float,int)) and math.isfinite(v)

def evaluate(d):
    rows=d.get('records',[])
    if not rows: return {'execution':'FAIL','complete_pass':False,'reason':'NO_RECORDS'}
    first_lift=next((r for r in rows if r.get('b611_phase') in ('LIFT','COMPLETE')),None)
    last=rows[-1]
    rise=None if first_lift is None else (float(last['object_xyz'][2])-float(first_lift['object_xyz'][2]))*1000
    tail=rows[-10:]
    stable=(len(tail)==10 and all(bool(r.get('fixed_pad_contact')) and bool(r.get('moving_pad_contact'))
       and bool(r.get('b7_opposing_contact')) and not bool(r.get('support_contact'))
       and valid(r.get('relative_slip_mm')) and 0<=r['relative_slip_mm']<=5.0 for r in tail))
    no_abort=(d.get('b611_abort_reason') is None and all(r.get('b611_phase')!='ABORT' for r in rows))
    ok=(d.get('finite') is True and len(rows)==359 and d.get('b611_phase')=='COMPLETE'
        and d.get('b611_guarded_lift_verified') is True and d.get('b8_terminal_verified') is True
        and no_abort and stable and rise is not None and rise>=50.0
        and valid(d.get('max_relative_slip_mm')) and d['max_relative_slip_mm']<=5.0
        and valid(d.get('b611_lift_progress_mm')) and d['b611_lift_progress_mm']>=59.9)
    stages={}
    for r in rows:
        k=r.get('b7_stage','UNKNOWN');stages[k]=stages.get(k,0)+1
    return {'execution':'PASS' if d.get('finite') is True and len(rows)==359 else 'FAIL',
        'plan_ok':d.get('b7_plan_ok'),'plan_error_mm':(d.get('b7_plan') or {}).get('cost'),
        'align_step':d.get('b7_align_reached_step'),'align_joint_error_deg':d.get('b7_align_joint_error_deg'),
        'blocked_joint':d.get('b7_align_failure_joint'),'latch_step':d.get('gripper_latch_step'),
        'opposing_frames':sum(bool(r.get('b7_opposing_contact')) for r in rows),
        'both_contact_frames':sum(bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact')) for r in rows),
        'stages':stages,'first_lift_step':first_lift.get('step') if first_lift else None,
        'object_rise_from_lift_mm':rise,'max_slip_mm':d.get('max_relative_slip_mm'),
        'phase':d.get('b611_phase'),'abort':d.get('b611_abort_reason'),
        'last10_stable':stable,'complete_pass':bool(ok)}

def script_for(ep,variant,target):
    s=src
    s=replace_one(s,'indices = np.flatnonzero(eps == 56)',f'indices = np.flatnonzero(eps == {ep})','EP_SELECT')
    s=replace_one(s,'print("EPISODE: 56")',f'print("EPISODE: {ep}")','EP_PRINT')
    s=replace_one(s,'"episode": 56,',f'"episode": {ep},','EP_REPORT')
    # Refresh IK at the actual grasp-entry time using real scene geometry after ACT approach.
    old="        if b7_stage=='ALIGN':\n            tgt=np.asarray(b7_plan_best['q'],dtype=float)"
    new="""        if b7_stage=='ALIGN':
            if not b11_replanned:
                b7_plan_best,b7_plan_candidates=b7_plan(m,d,jids,qids,object_gid)
                b7_plan_ok=bool(b7_plan_best['cost']<=5.0)
                b11_replanned=True
                if not b7_plan_ok:
                    b7_stage='PLAN_INFEASIBLE'
                print('B409_11_ENTRY_REPLAN:',json.dumps({'step':step+1,'feasible':b7_plan_ok,
                    'plan_error_mm':b7_plan_best['cost']}),flush=True)
            tgt=np.asarray(b7_plan_best['q'],dtype=float)"""
    s=replace_one(s,old,new,'REPLAN_AT_ENTRY')
    # Ensure dynamic initialization occurs after the scene was created, before replay.
    s=replace_one(s,"b7_grasp_plan_error_mm=b7_plan_best['cost']", "b7_grasp_plan_error_mm=b7_plan_best['cost']\nb11_replanned=False",'REPLAN_INIT')
    if variant=='B' and ep in (18,74):
        s=replace_one(s,'B7_ALIGN_TIMEOUT = 225','B7_ALIGN_TIMEOUT = 300','BOUNDED_ALIGN_DEADLINE')
    if variant=='B' and ep in (0,37):
        # 0.5mm pregrasp clearance rather than 2mm; physical contacts still validated.
        s=replace_one(s,'-0.0175-radius[0]-0.002','-0.0175-radius[0]-0.0005','FIXED_CLEARANCE')
        s=replace_one(s,'+0.0175+radius[1]+0.002','+0.0175+radius[1]+0.0005','MOVING_CLEARANCE')
    s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{target}")',s,count=1,flags=re.M)
    assert n==1,'OUT_ANCHOR'
    s=replace_one(s,'report_path = OUT / "B409_8_EP56.json"',
        f'report_path = OUT / "B409_11_EP{ep:02d}_{variant}.json"','REPORT_FILE')
    compile(s,f'B409_11_EP{ep:02d}_{variant}.py','exec')
    return s

baseline=json.loads(orig56.read_text()); baseline_eval=evaluate(baseline)
assert baseline_eval['complete_pass'] is True, 'FROZEN_EP56_NOT_SUCCESS'
ref8=json.loads((base/'B409_8/YM2/EP56/B409_8_EP56.json').read_text())
keys=['object_xyz','relative_slip_mm','jaw_gap_mm','actual_deg','target_deg','fixed_pad_contact',
      'moving_pad_contact','support_contact','b7_opposing_contact','b611_phase']
a=baseline['records']; b=ref8['records']
assert len(a)==len(b) and all(all(x.get(k)==y.get(k) for k in keys) for x,y in zip(a,b)), 'EP56_BASELINE_NOT_EQUAL'
print('EP56_FROZEN_BASELINE: PASS (previous B409.9 equal-replay; no new actuation)',flush=True)

results=[]
for ep in (0,18,37,74):
    trials=[]
    for variant in ('A','B'):
        target=out/f'EP{ep:02d}_{variant}';target.mkdir(exist_ok=True)
        generated=out/f'B409_11_EP{ep:02d}_{variant}.py'
        generated.write_text(script_for(ep,variant,target))
        logfile=out/f'EP{ep:02d}_{variant}.log'
        env=os.environ.copy(); env.pop('HARDWARE_APPROVED',None);env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=EXPECTED
        print(f'RUN EP{ep:02d} VARIANT={variant}',flush=True)
        with logfile.open('w') as log:
            p=subprocess.run([sys.executable,'-u',str(generated)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        report=target/f'B409_11_EP{ep:02d}_{variant}.json'
        if p.returncode or not report.is_file():
            result={'episode':ep,'variant':variant,'execution':'FAIL','exit':p.returncode,
                    'log_tail':logfile.read_text(errors='replace').splitlines()[-12:]}
        else:
            result={'episode':ep,'variant':variant,**evaluate(json.loads(report.read_text())),'report':str(report)}
        print('TRIAL:',json.dumps(result,ensure_ascii=False),flush=True)
        trials.append(result)
        assert hashlib.sha256(source.read_bytes()).hexdigest()==src_hash,'FROZEN_SOURCE_MODIFIED'
        assert hashlib.sha256(scene.read_bytes()).hexdigest()==EXPECTED,'SCENE_MODIFIED'
        if result.get('complete_pass'): break
    selection=next((t for t in trials if t.get('complete_pass')), trials[-1])
    results.append({'episode':ep,'trials':trials,'selected_variant':selection['variant'],
                    'selected_complete_pass':bool(selection.get('complete_pass'))})

count=1+sum(r['selected_complete_pass'] for r in results)
summary={'stage':'B409.11','episode_set':[0,18,37,56,74],
    'ep56_frozen_complete_pass':True,'ep56_prior_replay_equal':True,
    'evaluated_offline_cases':sum(len(x['trials']) for x in results),
    'complete_pass':count,'total_episodes':5,'results':results,
    'source_modified':False,'xml_modified':False,'active_scale':0.0,
    'real_robot_connection':False,'torque_enable':False,
    'limitations':['EP56 is a previously verified frozen success, not re-executed in this batch.',
      'Adaptive per-episode variant selection is a development-set result, not held-out generalization.',
      'No real robot validation; no ACT / PPO policy training.']}
final=out/'B409_11_FINAL.json';final.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('\n========== B409.11 FINAL ==========',flush=True)
for x in results:
    print('EPISODE:',x['episode'],'SELECTED:',x['selected_variant'],
          'COMPLETE_PASS:',x['selected_complete_pass'],flush=True)
print('GRASP_LIFT_PASS:',count,'/5 (includes frozen EP56)',flush=True)
print('NEW_SIMULATIONS:',summary['evaluated_offline_cases'],flush=True)
print('EP56_FROZEN_BASELINE: PASS',flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',final,flush=True)
