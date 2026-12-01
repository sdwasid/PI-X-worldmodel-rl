#!/usr/bin/env python3
"""B409.13. Offline-only geometry-constrained, closed-loop grasp entry.

Source: frozen B409.8 YM2 generated simulation; create four NEW episode scripts.
EP56 is a frozen independent positive reference and is never patched or replayed.
No model/XML/source mutation, hardware access or relaxed physical success gates.
"""
import hashlib, json, math, os, re, subprocess, sys
from pathlib import Path

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root = Path.cwd()
base = root / 'outputs/b409_mujoco'
out = base / 'B409_15'
out.mkdir(parents=True, exist_ok=True)
source = base / 'B409_8/B409_8_EP56_YM2.py'
scene = base / 'B409_4/scene_b409_bin1_physical.xml'
ref56 = base / 'B409_9/EP56/B409_9_EP56.json'
expected_xml_hash = '36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert all(p.is_file() for p in (source, scene, ref56)), 'FROZEN_SOURCE_OR_RESULT_MISSING'
assert hashlib.sha256(scene.read_bytes()).hexdigest() == expected_xml_hash, 'XML_HASH_MISMATCH'
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
src = source.read_text()
for anchor in ('b8_terminal_verified', "        if b7_stage=='ALIGN':", "        elif b7_stage=='CLOSE':", 'b7_plan_best', 'B611_MAX_SLIP_MM = 5.0'):
    assert anchor in src, f'SOURCE_ANCHOR_MISSING:{anchor}'
reference = json.loads(ref56.read_text())
assert reference.get('b8_terminal_verified') is True and reference.get('b611_phase') == 'COMPLETE', 'FROZEN_EP56_NOT_SUCCESS'

def once(s, old, new, tag):
    count = s.count(old)
    assert count == 1, f'{tag}:EXPECTED_1_GOT_{count}'
    return s.replace(old, new, 1)

# IMPORTANT DIFFERENCE from B409.11: optimizer now keeps the gripper at its
# LIVE OPEN ANGLE while solving ARM-only IK. Original B7 optimized the 6th
# gripper DOF, but ALIGN held it open; this mismatch could make "1mm plan error"
# and actual finger positions tens of millimeters apart.
helper = r'''
# B409.13: geometry-constrained LIVE arm-only grasp IK (MuJoCo offline).
from scipy.optimize import least_squares
B13_TARGET_HEIGHT_M = 0.010
B13_FACE_OFFSET_M = 0.002
B13_FIXED_TARGET_TOL_MM = 8.0
B13_MOVING_AXIS_TOL_MM = 14.0
B13_REPLAN_OBJECT_DRIFT_M = 0.003
B13_MAX_REPLANS = 5
B13_REPLAN_INTERVAL = 12
B13_ARM_TRUST_RAD = 1.40
B13_SAFE_JOINT_STEP_RAD = 0.020

def b13_finger_geometry(m, d, object_gid):
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'fixed_jaw_sph_tip1')
    v = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'moving_jaw_sph_tip1')
    assert f >= 0 and v >= 0
    p = np.array(d.geom_xpos[object_gid], dtype=float).copy()
    R = np.array(d.geom_xmat[object_gid], dtype=float).reshape(3,3).copy()
    fp = np.array(d.geom_xpos[f], dtype=float).copy()
    vp = np.array(d.geom_xpos[v], dtype=float).copy()
    target_f = p + R @ np.array([0.0, -0.0175-float(m.geom_size[f,0])-B13_FACE_OFFSET_M, B13_TARGET_HEIGHT_M])
    f_local = R.T @ (fp-p)
    v_local = R.T @ (vp-p)
    fixed_error = float(np.linalg.norm(fp-target_f)*1000.0)
    # Compare open jaw's X/Z alignment to object's +Y face, not to the
    # impossible CLOSED-jaw center when the actuator is still open.
    moving_axis_error = float(np.linalg.norm((v_local - np.array([0,0,B13_TARGET_HEIGHT_M]))[[0,2]])*1000.0)
    opening_direction = float(np.dot(vp-fp, R[:,1]) / (np.linalg.norm(vp-fp)+1e-12))
    return {'object_xyz':p.tolist(), 'fixed_error_mm':fixed_error,
        'moving_axis_error_mm':moving_axis_error,
        'opening_direction':opening_direction,
        'fixed_local_mm':(f_local*1000.0).tolist(),
        'moving_local_mm':(v_local*1000.0).tolist(),
        'target_fixed':target_f, 'object_R':R, 'fixed_geom':f, 'moving_geom':v}

def b13_geometry_good(geo):
    return (geo['fixed_error_mm'] <= B13_FIXED_TARGET_TOL_MM
        and geo['moving_axis_error_mm'] <= B13_MOVING_AXIS_TOL_MM
        and geo['opening_direction'] >= 0.80
        and geo['moving_local_mm'][1] > 20.0)

def b13_plan_open(m, d, jids, qids, object_gid):
    """Trust-region IK for five arm DOFs, SIXTH jaw angle FIXED at measured opening.

    Probe copy only, no live state mutation; align target to measured object.
    Reject IK that improves a theoretical cost by jumping to a remote branch.
    """
    geo = b13_finger_geometry(m, d, object_gid)
    cur = np.asarray(d.qpos[qids], dtype=float).copy()
    probe = mujoco.MjData(m)
    probe.qpos[:] = d.qpos
    probe.qvel[:] = 0.0
    probe.ctrl[:] = d.ctrl
    lo, hi = [], []
    for i, j in enumerate(jids[:5]):
        if bool(m.jnt_limited[int(j)]):
            a,b = map(float,m.jnt_range[int(j)])
        else:
            a,b = -np.pi,np.pi
        lo.append(max(a+1e-5, float(cur[i])-B13_ARM_TRUST_RAD))
        hi.append(min(b-1e-5, float(cur[i])+B13_ARM_TRUST_RAD))
    lo=np.asarray(lo);hi=np.asarray(hi)
    if bool(np.any(lo>=hi)):
        return {'ok':False,'reason':'TRUST_REGION_EMPTY','geometry':geo}
    p = np.asarray(geo['object_xyz'])
    R = np.asarray(geo['object_R'])
    tf = np.asarray(geo['target_fixed'])
    f,v = geo['fixed_geom'],geo['moving_geom']
    x0 = np.clip(cur[:5],lo+1e-7,hi-1e-7)
    def metrics(q5):
        probe.qpos[qids[:5]] = q5
        probe.qpos[qids[5]] = cur[5]  # keep measured jaw OPEN
        mujoco.mj_forward(m,probe)
        fp = np.asarray(probe.geom_xpos[f]); vp = np.asarray(probe.geom_xpos[v])
        vl = R.T @ (vp-p)
        # Constrain fixed-side contact, moving finger trajectory (X/Z),
        # and jaw axis orientation in world coordinates.
        local_sep=R.T @ (vp-fp)
        return np.r_[ (fp-tf), vl[[0,2]] - np.array([0,B13_TARGET_HEIGHT_M]),
            local_sep[[0,2]]*0.5 ]
    def residual(q5):
        return np.r_[metrics(q5), (q5-cur[:5])*0.002]
    seeds=[x0]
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
    candidates=[]
    for seed in seeds:
        sol=least_squares(residual,seed,bounds=(lo,hi),max_nfev=180,
                          xtol=1e-6,ftol=1e-6,gtol=1e-6)
        vec=metrics(sol.x)
        fixed_mm=float(np.linalg.norm(vec[:3])*1000)
        axis_mm=float(np.linalg.norm(vec[3:5])*1000)
        orientation_mm=float(np.linalg.norm(vec[5:])*2000)
        penalty=float(np.linalg.norm(sol.x-cur[:5]))
        q=np.r_[sol.x,cur[5]]
        candidates.append({'q':q.tolist(),'fixed_error_mm':fixed_mm,
            'moving_axis_error_mm':axis_mm,'orientation_error_mm':orientation_mm,
            'joint_change_rad':penalty,'optimizer_success':bool(sol.success),
            'score':fixed_mm+0.6*axis_mm+0.6*orientation_mm+1.5*penalty})
    # A lower weighted score cannot override hard geometric feasibility.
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
    best['best_any_orientation_mm']=min(c['orientation_error_mm'] for c in candidates)
    best['object_xyz_at_plan']=geo['object_xyz']
    return best
'''

align_block = r'''        if b7_stage=='ALIGN':
            cur=d.qpos[qids].copy()
            g=b13_finger_geometry(m,d,object_gid)
            obj=np.asarray(g['object_xyz'],dtype=float)
            drift=(float(np.linalg.norm(obj-b13_last_plan_object))
                if b13_last_plan_object is not None else float('inf'))
            if (b13_last_plan_object is None or
                (drift>B13_REPLAN_OBJECT_DRIFT_M
                 and b13_replans<B13_MAX_REPLANS
                 and step+1-b13_last_plan_step>=B13_REPLAN_INTERVAL)):
                candidate=b13_plan_open(m,d,jids,qids,object_gid)
                b13_replans+=1
                b13_last_plan_step=step+1
                b13_last_plan_object=obj.copy()
                b13_plan_history.append({'step':step+1,**candidate})
                print('B409_13_PLAN:',json.dumps({'step':step+1,'ok':candidate['ok'],
                    'reason':candidate['reason'],'fixed_error_mm':candidate.get('fixed_error_mm'),
                    'moving_axis_error_mm':candidate.get('moving_axis_error_mm'),
                    'orientation_error_mm':candidate.get('orientation_error_mm'),
                    'joint_change_rad':candidate.get('joint_change_rad'),
                    'candidate_count':candidate.get('candidate_count'),
                    'current_geometry_fixed_mm':g['fixed_error_mm'],
                    'current_geometry_moving_axis_mm':g['moving_axis_error_mm']}),flush=True)
                if candidate['ok']:
                    b13_target=np.asarray(candidate['q'],dtype=float)
                    b13_last_plan_status='PASS'
                    # Keep original contact-tested closing sign unchanged.
                    b7_plan_best['q']=b13_target.tolist()
                else:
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
                b7_stage='B13_PLAN_INFEASIBLE'
                b13_failure_reason=b13_last_plan_status
                ctrl[:6]=cur
            else:
                tgt=np.asarray(b13_target,dtype=float)
                err=tgt-cur
                ctrl[:5]=cur[:5]+np.clip(err[:5],-B13_SAFE_JOINT_STEP_RAD,B13_SAFE_JOINT_STEP_RAD)
                ctrl[5]=cur[5]
                for i in range(6):
                    jid=int(jids[i]);aid=int(aids[i])
                    if m.jnt_limited[jid]:
                        ctrl[i]=np.clip(ctrl[i],*m.jnt_range[jid])
                    if m.actuator_ctrllimited[aid]:
                        ctrl[i]=np.clip(ctrl[i],*m.actuator_ctrlrange[aid])
                b7_align_max_error_rad=float(np.max(np.abs(err[:5])))
                b7_align_joint_error_deg=np.rad2deg(err[:5]).tolist()
                # JOINT agreement alone is not enough; require *measured* geometry.
                if b7_align_max_error_rad<=B7_ALIGN_TOL_RAD and b13_geometry_good(g):
                    b7_stage='CLOSE'
                    b7_align_reached_step=step+1
                    b7_close_start_step=step+1
                    b7_close_cmd=float(cur[5])
                    b13_align_geometry=g
                    print('B409_13_GEOMETRY_ALIGN_PASS:',json.dumps({'step':step+1,
                        'fixed_error_mm':g['fixed_error_mm'],
                        'moving_axis_error_mm':g['moving_axis_error_mm'],
                        'opening_direction':g['opening_direction']}),flush=True)
                elif step+1>=B7_ALIGN_TIMEOUT:
                    b7_stage='ALIGN_TIMEOUT'
                    b7_align_failure_joint=int(np.argmax(np.abs(err[:5])))
                    b13_failure_reason='ALIGN_GEOMETRY_OR_JOINT_TIMEOUT'
                    print('B409_13_ALIGN_BLOCKED:',json.dumps({'step':step+1,
                        'joint_error_deg':b7_align_joint_error_deg,
                        'fixed_error_mm':g['fixed_error_mm'],
                        'moving_axis_error_mm':g['moving_axis_error_mm'],
                        'opening_direction':g['opening_direction']}),flush=True)
'''


def generate(ep):
    s=src
    s=once(s, 'indices = np.flatnonzero(eps == 56)',
        f'indices = np.flatnonzero(eps == {ep})','EP_SELECT')
    s=once(s, 'print("EPISODE: 56")',f'print("EPISODE: {ep}")','EP_PRINT')
    s=once(s, '"episode": 56,',f'"episode": {ep},','EP_REPORT')
    s=once(s, 'from b379_act_sim_adapter import act_to_mujoco',
        'from b379_act_sim_adapter import act_to_mujoco\n'+helper, 'HELPER_INSERT')
    marker='b7_grasp_plan_error_mm=b7_plan_best[\'cost\']'
    s=once(s, marker, marker+'''
# Per-episode live grasp plan, not derived from stale demonstration seed.
b13_last_plan_object=None
b13_last_plan_step=-1000
b13_replans=0
b13_target=None
b13_plan_history=[]
b13_last_plan_status='NOT_STARTED'
b13_failure_reason=None
b13_align_geometry=None
''', 'B13_INIT')
    start=s.index("        if b7_stage=='ALIGN':")
    end=s.index("        elif b7_stage=='CLOSE':",start)
    assert s.count("        if b7_stage=='ALIGN':")==1
    s=s[:start]+align_block+s[end:]
    # Do not allow closure when geometry has moved dramatically off the object.
    # Contact physics and the original closing command remain unchanged.
    close_guard = r'''        elif b7_stage=='CLOSE':
            b13_live=b13_finger_geometry(m,d,object_gid)
            if (not b13_geometry_good(b13_live)
                and not bool(b73_last_fixed_force>0.0 or b73_last_moving_force>0.0)):
                b7_stage='B13_GEOMETRY_LOST_BEFORE_CONTACT'
                b13_failure_reason='LIVE_CONTACT_ENTRY_GEOMETRY_LOST'
                ctrl[:6]=d.qpos[qids].copy()
                print('B409_13_CLOSE_BLOCKED:',json.dumps({'step':step+1,
                    'fixed_error_mm':b13_live['fixed_error_mm'],
                    'moving_axis_error_mm':b13_live['moving_axis_error_mm']}),flush=True)
            else:
'''
    # Indent original CLOSE body by 4 spaces so the geometry gate runs first.
    cs=s.index("        elif b7_stage=='CLOSE':")
    ce=s.index("        elif b7_stage in ('ALIGN_TIMEOUT','CLOSE_TIMEOUT'):", cs)
    old_body=s[cs+len("        elif b7_stage=='CLOSE':\n"):ce]
    assert 'b7_close_cmd' in old_body
    s=s[:cs]+close_guard+''.join('    '+line if line.strip() else line for line in old_body.splitlines(keepends=True))+s[ce:]
    # Extend safe HOLD state to include new explicit failure conditions.
    s=once(s, "elif b7_stage in ('ALIGN_TIMEOUT','CLOSE_TIMEOUT'):",
        "elif b7_stage in ('ALIGN_TIMEOUT','CLOSE_TIMEOUT','B13_PLAN_INFEASIBLE','B13_GEOMETRY_LOST_BEFORE_CONTACT'):",
        'B13_SAFE_STOP')
    report_anchor='report_path = OUT / "B409_8_EP56.json"'
    extra=r'''report['b13_live_ik'] = True
report['b13_plan_history'] = b13_plan_history
report['b13_failure_reason'] = b13_failure_reason
report['b13_last_plan_status'] = b13_last_plan_status
report['b13_replan_count'] = b13_replans
report['b13_align_geometry'] = ({k:v for k,v in b13_align_geometry.items()
    if k not in ('target_fixed','object_R')} if b13_align_geometry else None)
'''
    s=once(s,report_anchor,extra+f'report_path = OUT / "B409_15_EP{ep:02d}.json"','REPORT_INSERT')
    target=out/f'EP{ep:02d}';target.mkdir(parents=True,exist_ok=True)
    s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{target}")',s,count=1,flags=re.M)
    assert n==1,'OUT_PATH_ANCHOR'
    compile(s,f'B409_15_EP{ep:02d}.py','exec')
    script=out/f'B409_15_EP{ep:02d}.py'
    script.write_text(s)
    return script,target

def valid(x): return isinstance(x,(int,float)) and math.isfinite(x)
def evaluate(d):
    records=d.get('records',[])
    tail=records[-10:]
    first_lift=next((r for r in records if r.get('b611_phase') in ('LIFT','COMPLETE')),None)
    rise= (float(records[-1]['object_xyz'][2]-first_lift['object_xyz'][2])*1000.0
        if records and first_lift else None)
    last10=(len(tail)==10 and all(bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact'))
        and bool(r.get('b7_opposing_contact')) and not bool(r.get('support_contact'))
        and valid(r.get('relative_slip_mm')) and 0<=r['relative_slip_mm']<=5 for r in tail))
    no_abort=(d.get('b611_abort_reason') is None
        and not any(r.get('b611_phase')=='ABORT' for r in records))
    passed=(d.get('finite') is True and len(records)==359
        and d.get('b611_phase')=='COMPLETE' and d.get('b8_terminal_verified') is True
        and d.get('b611_guarded_lift_verified') is True and no_abort and last10
        and valid(rise) and rise>=50 and valid(d.get('max_relative_slip_mm'))
        and d['max_relative_slip_mm']<=5 and valid(d.get('b611_lift_progress_mm'))
        and d['b611_lift_progress_mm']>=59.9)
    return {'execution':'PASS' if d.get('finite') is True and len(records)==359 else 'FAIL',
        'plan_attempts':d.get('b13_replan_count'),
        'plan_feasible_count':sum(bool(x.get('ok')) for x in d.get('b13_plan_history',[])),
        'last_plan_reason':d.get('b13_last_plan_status'),
        'align_step':d.get('b7_align_reached_step'),
        'latch_step':d.get('gripper_latch_step'),
        'opposing_frames':sum(bool(r.get('b7_opposing_contact')) for r in records),
        'both_contact_frames':sum(bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact')) for r in records),
        'failure_reason':d.get('b13_failure_reason'),
        'final_stage':d.get('b7_last_stage'),
        'final_phase':d.get('b611_phase'), 'abort':d.get('b611_abort_reason'),
        'rise_mm':rise,'slip_mm':d.get('max_relative_slip_mm'),
        'last10_stable':last10, 'complete_pass':bool(passed)}

cases=[]
for ep in (0,18,37,74):
    script,target=generate(ep)
    print(f'RUN EP{ep:02d}: LIVE_OPEN_JAW_IK + GEOMETRY_GATED_CLOSE',flush=True)
    log=out/f'EP{ep:02d}.log'
    env=os.environ.copy();env.pop('HARDWARE_APPROVED',None)
    env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=expected_xml_hash
    with log.open('w') as f:
        proc=subprocess.run([sys.executable,'-u',str(script)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    report=target/f'B409_15_EP{ep:02d}.json'
    if proc.returncode or not report.is_file():
        case={'episode':ep,'execution':'FAIL','exit':proc.returncode,
              'log_tail':log.read_text(errors='replace').splitlines()[-15:]}
    else:
        case={'episode':ep,**evaluate(json.loads(report.read_text())),'report':str(report)}
    cases.append(case)
    print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash,'FROZEN_SOURCE_CHANGED'
    assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected_xml_hash,'XML_CHANGED'

# EP56 was purposely NOT modified or simulated: previously verified frozen success.
ref_cases=[{'episode':56,'complete_pass':True,'source':'B409.9 FROZEN PRIOR VALIDATION'}]
count=1+sum(c.get('complete_pass') is True for c in cases)
summary={'stage':'B409.15','run_episodes':[0,18,37,74],
    'frozen_reference_episode':56,'ep56_previous_baseline_pass':True,
    'new_simulations':4,'execution_pass':sum(c['execution']=='PASS' for c in cases),
    'grasp_lift_pass_including_frozen_ep56':count,'total_episodes':5,
    'new_cases':cases,'reference_cases':ref_cases,
    'original_source_modified':False,'xml_modified':False,
    'active_scale':0.0,'real_robot_connection':False,'torque_enable':False,
    'limitations':['EP56 is a PREVIOUS verified success and was not rerun here.',
      'No statistical generalization claim from five development episodes.',
      'Offline simulator only; no real-robot reward or PPO updates.']}
final=out/'B409_15_FINAL.json'
final.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('\n========== B409.15 FINAL ==========',flush=True)
for c in cases: print('EPISODE:',c['episode'],'COMPLETE_PASS:',c.get('complete_pass'),
    'FAILURE:',c.get('failure_reason') or c.get('last_plan_reason'),flush=True)
print('NEW_EXECUTION_PASS:',summary['execution_pass'],'/4',flush=True)
print('GRASP_LIFT_PASS:',count,'/5 (EP56 frozen previous pass)',flush=True)
print('EP56_BASELINE: FROZEN_PREVIOUS_PASS',flush=True)
print('ORIGINAL_SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',final,flush=True)
