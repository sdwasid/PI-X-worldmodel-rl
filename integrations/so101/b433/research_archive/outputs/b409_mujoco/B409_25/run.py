#!/usr/bin/env python3
"""B409.25: execute B409.24 bounded detour INSIDE EP18 MuJoCo episode.

Produces a new derived child only. Does not alter source/XML/EP56.
The result is empirical, never assumes that safe 4-frame detour implies grasp.
"""
import hashlib, json, os, re, subprocess, sys, math
from pathlib import Path
assert os.getenv('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.getenv('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root = Path.cwd()
base = root / 'outputs/b409_mujoco'
out = base / 'B409_25'
out.mkdir(parents=True, exist_ok=True)
source = base / 'B409_24/B409_24_EP18_LOOKAHEAD.py'
scanpath = base / 'B409_24/B409_24_BEAM.json'
scene = base / 'B409_4/scene_b409_bin1_physical.xml'
ref = base / 'B409_9/EP56/B409_9_EP56.json'
expected = '36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert all(x.is_file() for x in (source,scanpath,scene,ref)), 'MISSING_SOURCE_OR_BASELINE'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'XML_HASH_MISMATCH'
ref56=json.loads(ref.read_text())
assert ref56.get('b611_phase')=='COMPLETE' and ref56.get('b8_terminal_verified') is True, 'EP56_REFERENCE_NOT_PASS'
scan=json.loads(scanpath.read_text())
path=scan.get('best_path')
assert path==['J3_P','J2_M','J1_P','GOAL'],f'UNEXPECTED_FROZEN_B24_PATH_{path}'
assert scan.get('best_max_object_drift_mm')==0.0,'B24_SCAN_NONZERO_OBJECT_DRIFT'
source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
ref_sha=hashlib.sha256(ref.read_bytes()).hexdigest()
s=source.read_text()
# B24's builder appended a write in B409_24; change that destination to B409_25.
s=s.replace(str(base/'B409_24'),str(out))
# Prepare the frozen detour plus runtime audit. All variables are initialised
# in the same place where the B24 branch state is set up.
init_anchor='b24_scan = None\n'
assert s.count(init_anchor)==1,f'B25_INIT_ANCHOR_{s.count(init_anchor)}'
s=s.replace(init_anchor,init_anchor+'''# B409.25: exact frozen B24 four-step candidate, executed only after stall.
import re as b25_re
b25_path = ['J3_P','J2_M','J1_P','GOAL']
b25_path_index = 0
b25_path_started_step = None
b25_path_executed = []
b25_path_rejected = None
b25_path_failed = False
b25_max_drift_mm = 0.0
b25_first_unexpected_contact = None
b25_steps_with_zero_alpha = 0
b25_initial_object_pos = None
b25_total_guard_checks = 0
b25_env_clearance_checks = 0
b25_original_scan_done = False
''',1)
anchor='        if b22_selected is None:\n'
assert s.count(anchor)==1,f'B25_SELECTION_ANCHOR_{s.count(anchor)}'
inject=r'''        # B409.25: the B409.24 branch search has now completed in the
        # CURRENT live state, at the first stalled ALIGN command. Run its
        # frozen four commands on d, but only after a fresh preflight.
        if b24_scan is not None and not b25_original_scan_done:
            b25_original_scan_done = True
            b25_path_started_step = b21_step
            b25_initial_object_pos = np.asarray(d.geom_xpos[object_gid],dtype=float).copy()
            assert b24_scan['best_path'] == b25_path, 'BRANCH_PATH_CHANGED'
            print('B409_25_DETOUR_START:',json.dumps({'step':b21_step,'path':b25_path}),flush=True)
        if (b25_original_scan_done and not b25_path_failed and
            b25_path_index < len(b25_path) and b7_stage == 'ALIGN'):
            b25_name=b25_path[b25_path_index]
            b25_trial=np.asarray(d.qpos[qids],dtype=float).copy()
            if b25_name=='GOAL':
                b25_trial[:5]+=np.clip(b22_desired[:5]-b25_trial[:5],-0.02,0.02)
            else:
                b25_m=b25_re.fullmatch(r'J([0-4])_([PM])',b25_name)
                assert b25_m, f'UNEXPECTED_DETOUR_COMMAND_{b25_name}'
                b25_joint=int(b25_m.group(1))
                b25_trial[b25_joint]+=(0.02 if b25_m.group(2)=='P' else -0.02)
            for b25_i in range(6):
                b25_jid,b25_aid=int(jids[b25_i]),int(aids[b25_i])
                if m.jnt_limited[b25_jid]:
                    b25_trial[b25_i]=np.clip(b25_trial[b25_i],*m.jnt_range[b25_jid])
                if m.actuator_ctrllimited[b25_aid]:
                    b25_trial[b25_i]=np.clip(b25_trial[b25_i],*m.actuator_ctrlrange[b25_aid])
            mujoco.mj_getState(m,d,b21_state,b21_state_spec)
            mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
            b21_probe.ctrl[:]=d.ctrl[:]
            b21_probe.ctrl[aids]=b25_trial
            mujoco.mj_forward(m,b21_probe)
            # All robot/object contacts are disallowed during ALIGN.
            # Also reject NEW robot--world/table/container contacts (relative
            # to contacts already present at the start of the trial).
            def b25_robot_environment_pairs(state):
                pairs=set()
                for ci in range(state.ncon):
                    c=state.contact[ci]
                    g1,g2=int(c.geom1),int(c.geom2)
                    b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
                    if object_gid in (g1,g2):continue
                    if (b1==0) != (b2==0):pairs.add(tuple(sorted((g1,g2))))
                return pairs
            b25_existing_env=b25_robot_environment_pairs(d)
            b25_bad=None;b25_trial_drift=0.0
            for b25_sub in range(SUBSTEPS):
                mujoco.mj_step(m,b21_probe)
                b25_total_guard_checks+=1
                b25_trial_drift=max(b25_trial_drift,float(np.linalg.norm(
                    b21_probe.geom_xpos[object_gid]-b25_initial_object_pos)*1000.0))
                if b25_trial_drift>1.0:
                    b25_bad={'substep':b25_sub+1,'reason':'OBJECT_DRIFT_GT_1MM',
                             'drift_mm':b25_trial_drift};break
                for b25_ci in range(b21_probe.ncon):
                    b25_c=b21_probe.contact[b25_ci]
                    g1,g2=int(b25_c.geom1),int(b25_c.geom2)
                    if object_gid not in (g1,g2):continue
                    gother=g2 if g1==object_gid else g1
                    if int(m.geom_bodyid[gother])==0:continue
                    b25_bad={'substep':b25_sub+1,'reason':'ROBOT_OBJECT_CONTACT',
                         'geom':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,gother)};break
                if b25_bad is not None:break
                b25_env_clearance_checks+=1
                extra=b25_robot_environment_pairs(b21_probe)-b25_existing_env
                if extra:
                    b25_bad={'substep':b25_sub+1,'reason':'NEW_ROBOT_ENV_CONTACT',
                             'geom_pairs':[list(x) for x in sorted(extra)]};break
            if b25_bad is not None:
                b25_path_failed=True
                b25_path_rejected={'step':b21_step,'name':b25_name,**b25_bad}
                # Never execute a rejected detour command.
                print('B409_25_DETOUR_REJECTED:',json.dumps(b25_path_rejected),flush=True)
            else:
                b22_selected=b25_trial
                b22_selected_alpha=-1.0  # explicit detour marker
                b25_path_executed.append({'step':b21_step,'name':b25_name,
                    'object_drift_mm_preview':b25_trial_drift})
                b25_path_index+=1
                b25_max_drift_mm=max(b25_max_drift_mm,b25_trial_drift)
                print('B409_25_DETOUR_EXECUTE:',json.dumps(b25_path_executed[-1]),flush=True)
        # If the explicit safe detour is blocked, hold rather than silently
        # overriding the failed path with an unvalidated jump.
        if b25_path_failed and b7_stage=='ALIGN':
            b22_selected=b22_hold.copy()
            b22_selected_alpha=0.0
        # Protect AGAINST NEW robot-environment collision on the ordinary
        # line-search selection as well; old B22 guarded only robot-object.
        # For CLOSE/HOLD/LIFT, intended pad contacts must remain available:
        # reject new environment contacts, but not object contacts.
        if b22_selected is not None and b21_step>=90:
            mujoco.mj_getState(m,d,b21_state,b21_state_spec)
            mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
            b21_probe.ctrl[:]=d.ctrl[:]
            b21_probe.ctrl[aids]=b22_selected
            mujoco.mj_forward(m,b21_probe)
            b25_initial_pairs=set()
            for ci in range(d.ncon):
                c=d.contact[ci];g1,g2=int(c.geom1),int(c.geom2)
                if object_gid in (g1,g2):continue
                if (int(m.geom_bodyid[g1])==0)!=(int(m.geom_bodyid[g2])==0):
                    b25_initial_pairs.add(tuple(sorted((g1,g2))))
            b25_violation=None
            for sub in range(SUBSTEPS):
                mujoco.mj_step(m,b21_probe)
                b25_env_clearance_checks+=1
                for ci in range(b21_probe.ncon):
                    c=b21_probe.contact[ci];g1,g2=int(c.geom1),int(c.geom2)
                    if object_gid in (g1,g2):continue
                    if (int(m.geom_bodyid[g1])==0)!=(int(m.geom_bodyid[g2])==0):
                        if tuple(sorted((g1,g2))) not in b25_initial_pairs:
                            b25_violation={'step':b21_step,'substep':sub+1,
                                'reason':'NEW_ROBOT_ENV_CONTACT','geoms':[g1,g2]};break
                if b25_violation:break
            if b25_violation:
                if b25_first_unexpected_contact is None:
                    b25_first_unexpected_contact=b25_violation
                if b22_selected_alpha == -1.0 and b25_path_executed:
                    b25_path_rejected={'step':b21_step,'name':b25_path_executed[-1]['name'],
                        **b25_violation}
                    b25_path_executed.pop()
                    b25_path_index-=1
                    b25_path_failed=True
                b22_selected=b22_hold.copy();b22_selected_alpha=0.0
                print('B409_25_ENV_VETO:',json.dumps(b25_violation),flush=True)
        if b22_selected_alpha == 0.0:
            b25_steps_with_zero_alpha+=1
'''
s=s.replace(anchor,inject+anchor,1)
# Require the original report to be emitted to a B25-only directory.
s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{out/"EP18"}")',s,count=1,flags=re.M)
assert n==1,'OUT_PATH_ANCHOR_MISMATCH'
# In the original B22 line search ALL robot-object contact was vetoed.
# Once CLOSE begins, that would make a successful grasp physically impossible.
# Permit only recognized opposing pad contacts at CLOSE/LATCHED/HOLD/LIFT;
# unexpected robot-object contact still vetoed. Do not change force/slip gate.
contact_anchor="                    b22_collision={'step':b21_step,'substep':b22_sub+1,'geom':b22_name,"
assert s.count(contact_anchor)==1,f'B25_CONTACT_POLICY_ANCHOR_{s.count(contact_anchor)}'
contact_policy='''                    # Only during intentional grasp phases may pad-object
                    # contact be expected. During ALIGN all are forbidden.
                    b25_grasp_phase=(b7_stage in ('CLOSE','LATCHED') or
                        gripper_latched or b611_phase in ('HOLD','LIFT','COMPLETE'))
                    if b25_grasp_phase and b22_name.startswith(
                        ('fixed_jaw_sph_tip','moving_jaw_sph_tip')):
                        continue
'''
s=s.replace(contact_anchor,contact_policy+contact_anchor,1)
# B24 source may leave trace in B24; replacing absolute paths above redirects it.
# Append the integration evidence after the 359-step normal episode completes.
s+='''\n# B409.25: full-episode integration status, separate audit JSON.
b25_evidence={
    'frozen_candidate_path':b25_path,
    'detour_started_step':b25_path_started_step,
    'detour_path_executed':b25_path_executed,
    'detour_steps_accepted':len(b25_path_executed),
    'detour_all_four_accepted':len(b25_path_executed)==4,
    'detour_rejected':b25_path_rejected,
    'detour_max_object_drift_preview_mm':b25_max_drift_mm,
    'first_new_robot_environment_contact_veto':b25_first_unexpected_contact,
    'physics_substep_preflight_checks':b25_total_guard_checks,
    'environment_substep_preflight_checks':b25_env_clearance_checks,
    'zero_alpha_control_frames':b25_steps_with_zero_alpha,
    'grasp_state_machine_phase':b611_phase,
    'grasp_latch_step':gripper_latch_step,
    'align_step':b7_align_reached_step,
    'abort_reason':b611_abort_reason,
    'note':'Detour substeps validated before use; completion requires physical evidence.'}
Path(r"'''+str(out/'B409_25_DETOUR_EVIDENCE.json')+'''").write_text(
    json.dumps(b25_evidence,indent=2,ensure_ascii=False))
print('B409_25_DETOUR_EVIDENCE:',json.dumps(b25_evidence),flush=True)
'''
child=out/'B409_25_EP18_INTEGRATED.py'
compile(s,str(child),'exec')
child.write_text(s)
print('B409.25 BUILD_PASS: YES',flush=True)
print('B409.25 RUN: EP18 FULL 359-FRAME SIM + FOUR-STEP DETOUR PREFLIGHT',flush=True)
env=os.environ.copy();env.pop('HARDWARE_APPROVED',None)
env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=expected
log=out/'CHILD.log'
with log.open('w') as f:
    proc=subprocess.run([sys.executable,'-u',str(child)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
if proc.returncode:
    print('CHILD_FAIL:',proc.returncode,flush=True)
    print('\n'.join(log.read_text(errors='replace').splitlines()[-50:]),flush=True)
    raise SystemExit(proc.returncode)
evidence_path=out/'B409_25_DETOUR_EVIDENCE.json'
assert evidence_path.exists(),'EVIDENCE_NOT_WRITTEN'
evidence=json.loads(evidence_path.read_text())
# B24 source was built from B22 and writes a B22-formatted EP18 report.
report_candidates=sorted((out/'EP18').glob('*.json'))
reports=[]
for candidate in report_candidates:
    try:
        d=json.loads(candidate.read_text())
        if isinstance(d,dict) and isinstance(d.get('records'),list):
            reports.append((candidate,d))
    except (ValueError,OSError):pass
assert len(reports)==1,f'EXPECTED_ONE_EPISODE_REPORT_FOUND_{[str(p) for p,_ in reports]}'
report_path,d=reports[0]
records=d['records'];tail=records[-10:]
def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)
first_lift=next((r for r in records if r.get('b611_phase') in ('LIFT','COMPLETE')),None)
final_rise=(1000*(float(records[-1]['object_xyz'][2])-float(first_lift['object_xyz'][2]))
            if first_lift else None)
stable=(len(tail)==10 and all(
    bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact') and r.get('b7_opposing_contact'))
    and not bool(r.get('support_contact')) and finite(r.get('relative_slip_mm'))
    and 0<=r['relative_slip_mm']<=5 for r in tail))
no_abort=(d.get('b611_abort_reason') is None and not any(r.get('b611_phase')=='ABORT' for r in records))
complete=(d.get('finite') is True and len(records)==359
          and d.get('b611_phase')=='COMPLETE' and d.get('b8_terminal_verified') is True
          and no_abort and stable and finite(final_rise) and final_rise>=50
          and finite(d.get('max_relative_slip_mm')) and d['max_relative_slip_mm']<=5
          and finite(d.get('b611_lift_progress_mm')) and d['b611_lift_progress_mm']>=59.9)
case={'episode':18,'execution':'PASS' if len(records)==359 and d.get('finite') is True else 'FAIL',
      'detour_attempted':bool(evidence['detour_path_executed']),
      'detour_accepted_steps':evidence['detour_steps_accepted'],
      'detour_four_steps_accepted':evidence['detour_all_four_accepted'],
      'detour_rejected':evidence['detour_rejected'],
      'first_env_contact_veto':evidence['first_new_robot_environment_contact_veto'],
      'zero_alpha_frames':evidence['zero_alpha_control_frames'],
      'align_step':d.get('b7_align_reached_step'),
      'latch_step':d.get('gripper_latch_step'),
      'phase':d.get('b611_phase'), 'abort':d.get('b611_abort_reason'),
      'first_lift_step':first_lift['step'] if first_lift else None,
      'final_object_rise_mm':final_rise,
      'max_slip_mm':d.get('max_relative_slip_mm'), 'stable_last10':stable,
      'complete_pass':bool(complete), 'report':str(report_path)}
assert hashlib.sha256(source.read_bytes()).hexdigest()==source_sha,'SOURCE_CHANGED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'SCENE_CHANGED'
assert hashlib.sha256(ref.read_bytes()).hexdigest()==ref_sha,'EP56_REFERENCE_CHANGED'
final={'stage':'B409.25','case':case,'detour_evidence':evidence,
       'ep56_frozen_previous_pass':True,
       'grasp_lift_pass_including_prior_frozen_ep56':int(complete)+1,
       'original_source_modified':False,'xml_modified':False,
       'active_scale':0.0,'real_robot_connected':False,'torque_enabled':False,
       'limitations':['Four-step detour does not certify a collision-free global path.',
                      'EP56 previously validated; not rerun.',
                      'Robot/object contacts must become intentional only in CLOSE/HOLD/LIFT.',
                      'Only sim, not real robot.']}
p=out/'B409_25_FINAL.json'
p.write_text(json.dumps(final,indent=2,ensure_ascii=False))
print('========== B409.25 FINAL ==========',flush=True)
print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
print('GRASP_LIFT_PASS:',int(complete)+1,'/5 (EP56 frozen; other 3 not rerun)',flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',p,flush=True)
