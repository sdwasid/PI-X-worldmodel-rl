#!/usr/bin/env python3
"""B409.7 offline grasp-entry planner, two-case batch; does not touch robot interfaces."""
import os, sys, re, json, hashlib, subprocess, pathlib
P=pathlib.Path
assert os.environ.get('ACTIVE_SCALE')=='0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root=P.cwd()
base=root/'outputs/b409_mujoco/B409_6'
src=base/'B409_6_20/B409_6_20_EP56_YM2.py'
scene=root/'outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml'
out=root/'outputs/b409_mujoco/B409_7_3'
out.mkdir(parents=True,exist_ok=True)
expected='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert src.is_file() and scene.is_file(), 'MISSING_SOURCE_OR_SCENE'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected, 'SCENE_HASH_MISMATCH'
source_hash=hashlib.sha256(src.read_bytes()).hexdigest()
original=src.read_text()

def once(s,a,b,tag):
    n=s.count(a)
    assert n==1,f'{tag}: EXPECT_1_GOT_{n}'
    return s.replace(a,b,1)

# In source there is an original 3mm tip3 pad; preserve actual model properties
# and only add commanded contact-level gate, never alter collision filters.
new_intro='''
# B409.7 dynamic two-sided grasp planning; offline simulation only.
from scipy.optimize import least_squares
# Force remains a contact quality indicator, not a hard physical success claim.
B73_JAW_STEP_RAD = 0.0015
B73_JAW_TOTAL_LIMIT_RAD = 0.040
B73_FORCE_SOFT_CEILING_N = 12.0
B73_SLIP_INTERVENTION_STOP_MM = 4.0
B7_CONTACT_MIN_N = 0.8
B7_OPPOSING_DOT = -0.80
B7_ALIGN_STEP = 0.020
B7_CLOSE_STEP = 0.006
B7_ALIGN_START = 90
B7_ALIGN_TOL_RAD = 0.040
B7_ALIGN_TIMEOUT = 225  # arm-only alignment, bounded wall-clock
B7_CLOSE_TIMEOUT = 90    # relative to entering CLOSE
B7_GRASP_HEIGHTS_M = (0.010, 0.020)
B7_FINGER_BODY_NAMES = ('fixed_jaw_sph_tip1', 'moving_jaw_sph_tip1')

def b7_rotation(q):
    arr = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(arr, np.asarray(q, dtype=float))
    return arr.reshape(3, 3)

def b7_face(p_world, object_center, R, half):
    local = R.T @ (np.asarray(p_world) - object_center)
    axis = int(np.argmin(np.abs(np.abs(local) - half)))
    return ('+' if local[axis] >= 0 else '-') + 'XYZ'[axis]

def b7_valid_pair(contacts, center, quat, fixed_ids, moving_ids, object_gid):
    R=b7_rotation(quat)
    half=np.array([0.030, 0.0175, 0.0525])
    f=[]; v=[]
    for item in contacts:
        c=item['contact']; other=item['other']; force=item['force']
        if force < B7_CONTACT_MIN_N:
            continue
        n=np.asarray(c.frame, dtype=float).reshape(3,3)[0]
        # MuJoCo contact frame normal points geom1 -> geom2.
        if int(c.geom1)==object_gid:
            n=-n
        item=(b7_face(c.pos,center,R,half),n,force,int(other))
        if other in fixed_ids: f.append(item)
        if other in moving_ids: v.append(item)
    return any(
        ff[0]=='-Y' and vv[0]=='+Y'
        and float(np.dot(ff[1],vv[1])) <= B7_OPPOSING_DOT
        for ff in f for vv in v
    )

def b7_plan(m,d,jids,qids,object_gid):
    """Independent FK probes; no mutation of live MjData or scene."""
    gd=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n)
        for n in B7_FINGER_BODY_NAMES]
    assert min(gd)>=0
    test=mujoco.MjData(m)
    test.qpos[:]=d.qpos
    test.qvel[:]=0
    test.ctrl[:]=d.ctrl
    mujoco.mj_forward(m,test)
    obj_p=d.geom_xpos[object_gid].copy()
    obj_R=d.geom_xmat[object_gid].reshape(3,3).copy()
    # Seed IK from the recorded demonstration near the contact window,
    # not from the episode's distant initial arm pose.
    ref=np.asarray(act_to_mujoco(states[122],m),dtype=float).copy()
    lower=[];upper=[]
    for j in jids:
        if m.jnt_limited[j]:
            lo,hi=m.jnt_range[j]
        else:
            lo,hi=-np.pi,np.pi
        lower.append(lo);upper.append(hi)
    lower=np.asarray(lower);upper=np.asarray(upper)
    ref=np.clip(ref,lower+1e-5,upper-1e-5)
    candidate=[]
    for height in B7_GRASP_HEIGHTS_M:
        # sphere-center targets ~2mm away from both Y surfaces,
        # then close with measured jaw direction while keeping the arm steady.
        radius=[float(m.geom_size[g,0]) for g in gd]
        pF=obj_p+obj_R@np.array([0,-0.0175-radius[0]-0.002,height])
        pM=obj_p+obj_R@np.array([0,+0.0175+radius[1]+0.002,height])
        def residual(q):
            test.qpos[qids]=q
            mujoco.mj_forward(m,test)
            return np.r_[
                (test.geom_xpos[gd[0]]-pF)*1.0,
                (test.geom_xpos[gd[1]]-pM)*1.0,
                (q-ref)*0.0005,
            ]
        sol=least_squares(residual,ref,bounds=(lower,upper),max_nfev=250)
        test.qpos[qids]=sol.x
        mujoco.mj_forward(m,test)
        err=[float(np.linalg.norm(test.geom_xpos[g]-t)*1000)
             for g,t in zip(gd,[pF,pM])]
        candidate.append({'height_mm':height*1000,'q':sol.x.tolist(),
            'errors_mm':err,'cost':max(err),'optimizer_success':bool(sol.success)})
    best=min(candidate,key=lambda x:x['cost'])
    # Determine closure direction from the model's jaw opening response.
    test.qpos[qids]=ref
    mujoco.mj_forward(m,test)
    sep0=np.linalg.norm(test.geom_xpos[gd[0]]-test.geom_xpos[gd[1]])
    gidx=int(qids[5]); qplus=ref.copy();qminus=ref.copy()
    qplus[5]=min(upper[5]-1e-5,ref[5]+0.02)
    qminus[5]=max(lower[5]+1e-5,ref[5]-0.02)
    test.qpos[qids]=qplus;mujoco.mj_forward(m,test)
    sepplus=np.linalg.norm(test.geom_xpos[gd[0]]-test.geom_xpos[gd[1]])
    test.qpos[qids]=qminus;mujoco.mj_forward(m,test)
    sepminus=np.linalg.norm(test.geom_xpos[gd[0]]-test.geom_xpos[gd[1]])
    close_sign = 1.0 if sepplus<sepminus else -1.0
    best['close_sign']=close_sign
    best['jaw_separation_m_at_reference']=float(sep0)
    best['jaw_response_m_per_0p04rad']=float(sepplus-sepminus)
    return best,candidate
'''
original=once(original,'from b379_act_sim_adapter import act_to_mujoco','from b379_act_sim_adapter import act_to_mujoco\n'+new_intro,'INTRO')

# At initialization after settle, create numeric 6-DOF plan from real model and object pose.
plan_initialize='''
# B409.7: make a geometry-consistent two-sided entry plan before episode control.
b7_plan_best,b7_plan_candidates=b7_plan(m,d,jids,qids,object_gid)
b7_plan_ok=(b7_plan_best['cost'] <= 5.0)
b7_stage='ACT' if b7_plan_ok else 'PLAN_INFEASIBLE'
b7_close_cmd=None
b73_hold_close_total=0.0
b73_hold_close_steps=0
b73_last_fixed_force=0.0
b73_last_moving_force=0.0
b73_last_slip=0.0
b73_close_block_reason=None
b73_first_opposing_loss_step=None
b73_first_both_loss_step=None
b7_pair_streak=0
b7_pair_frames=0
b7_align_reached_step=None
b7_close_start_step=None
b7_closed_step=None
b7_align_max_error_rad=None
b7_align_joint_error_deg=None
b7_align_failure_joint=None
b7_latch_geometry_ok=False
b7_grasp_plan_error_mm=b7_plan_best['cost']
print('B409_7_GRASP_PLAN:',json.dumps({'feasible':b7_plan_ok,
    'best':b7_plan_best,'candidates':b7_plan_candidates}))
'''
original=once(original,'# --------------------------------------------------\n# 4. DYNAMIC ACT REPLAY',plan_initialize+'\n# --------------------------------------------------\n# 4. DYNAMIC ACT REPLAY','PLAN_INIT')

# Set controlled align/close command before actuator send, replacing ACT commands only
# in PRE-LATCH. Post-latch standard guarded lift policy is preserved.
control='''
    # B409.7: ACT approach -> dual-face alignment -> guarded closure.
    if not gripper_latched and b7_plan_ok:
        if b7_stage=='ACT' and step+1>=B7_ALIGN_START:
            b7_stage='ALIGN'
        if b7_stage=='ALIGN':
            tgt=np.asarray(b7_plan_best['q'],dtype=float)
            cur=d.qpos[qids].copy()
            err=tgt-cur
            # Arm-only: do not force the IK solver's sixth (jaw) target
            # during positioning. Jaw is held at its measured angle.
            ctrl[:5]=cur[:5]+np.clip(err[:5],-B7_ALIGN_STEP,B7_ALIGN_STEP)
            ctrl[5]=cur[5]
            for i in range(6):
                jid=int(jids[i]);aid=int(aids[i])
                if m.jnt_limited[jid]:
                    ctrl[i]=np.clip(ctrl[i],*m.jnt_range[jid])
                if m.actuator_ctrllimited[aid]:
                    ctrl[i]=np.clip(ctrl[i],*m.actuator_ctrlrange[aid])
            b7_align_max_error_rad=float(np.max(np.abs(err[:5])))
            b7_align_joint_error_deg=np.rad2deg(err[:5]).tolist()
            if b7_align_max_error_rad<=B7_ALIGN_TOL_RAD:
                b7_stage='CLOSE'
                b7_align_reached_step=step+1
                b7_close_start_step=step+1
                b7_close_cmd=float(cur[5])
            elif step+1>=B7_ALIGN_TIMEOUT:
                b7_stage='ALIGN_TIMEOUT'
                b7_align_failure_joint=int(np.argmax(np.abs(err[:5])))
                print('B7_ARM_ALIGN_BLOCKED:',json.dumps({'frame':step+1,
                    'worst_joint_index':b7_align_failure_joint,
                    'error_deg':b7_align_joint_error_deg,
                    'actual_deg':np.rad2deg(cur[:5]).tolist(),
                    'target_deg':np.rad2deg(tgt[:5]).tolist()}),flush=True)
        elif b7_stage=='CLOSE':
            # Measured closing sign from fingertip distance derivative.
            # Maintain model's pose while moving the jaw gradually.
            ctrl[:5]=np.asarray(b7_plan_best['q'][:5],dtype=float)
            if b7_close_cmd is None:
                b7_close_cmd=float(d.qpos[qids[5]])
            b7_close_cmd+=b7_plan_best['close_sign']*B7_CLOSE_STEP
            j=int(jids[5]);a=int(aids[5])
            lo=max(m.jnt_range[j,0],m.actuator_ctrlrange[a,0])
            hi=min(m.jnt_range[j,1],m.actuator_ctrlrange[a,1])
            b7_close_cmd=float(np.clip(b7_close_cmd,lo,hi))
            ctrl[5]=b7_close_cmd
            if b7_close_start_step is not None and (step+1-b7_close_start_step)>=B7_CLOSE_TIMEOUT:
                b7_stage='CLOSE_TIMEOUT'
        elif b7_stage in ('ALIGN_TIMEOUT','CLOSE_TIMEOUT'):
            ctrl[:6]=d.qpos[qids].copy()
    if not gripper_latched and not b7_plan_ok:
        ctrl[:6]=d.qpos[qids].copy()

    # B409.7.3: maintain a *limited* jaw closing command during HOLD.
    # This changes only the jaw actuator target; physical contact feedback
    # and all original HOLD/LIFT abort gates remain active.
    if gripper_latched and b611_phase == 'HOLD':
        b73_can_close=(
            b73_hold_close_total < B73_JAW_TOTAL_LIMIT_RAD
            and max(b73_last_fixed_force,b73_last_moving_force) < B73_FORCE_SOFT_CEILING_N
            and b73_last_slip < B73_SLIP_INTERVENTION_STOP_MM
        )
        if b73_can_close:
            b73_increment=min(B73_JAW_STEP_RAD,
                B73_JAW_TOTAL_LIMIT_RAD-b73_hold_close_total)
            b73_cmd=(float(gripper_latch_target)
                + float(b7_plan_best['close_sign'])
                * b73_increment)
            j=int(jids[5]);a=int(aids[5])
            lo=max(float(m.jnt_range[j,0]),float(m.actuator_ctrlrange[a,0]))
            hi=min(float(m.jnt_range[j,1]),float(m.actuator_ctrlrange[a,1]))
            b73_cmd=float(np.clip(b73_cmd,lo,hi))
            b73_actual_increment=abs(b73_cmd-float(gripper_latch_target))
            if b73_actual_increment > 1e-8:
                b73_hold_close_total+=b73_actual_increment
                b73_hold_close_steps+=1
            else:
                b73_close_block_reason='JAW_CONTROL_LIMIT_REACHED'
            ctrl[5]=b73_cmd
            gripper_latch_target=b73_cmd
        else:
            if b73_hold_close_total >= B73_JAW_TOTAL_LIMIT_RAD-1e-8:
                b73_close_block_reason='CLOSURE_INCREMENT_CAP'
            elif max(b73_last_fixed_force,b73_last_moving_force) >= B73_FORCE_SOFT_CEILING_N:
                b73_close_block_reason='CONTACT_FORCE_SOFT_CEILING'
            else:
                b73_close_block_reason='SLIP_INTERVENTION_STOP'
'''
original=once(original,'    d.ctrl[aids] = ctrl',control+'\n    d.ctrl[aids] = ctrl','CONTROL_PATCH')

# Detect contact geometry using actual contact frame and force values, no fabricated forces.
geo='''
    b7_pairs=[]
    for b7_ci in range(d.ncon):
        b7_c=d.contact[b7_ci]
        if int(b7_c.geom1)==object_gid:
            b7_other=int(b7_c.geom2)
        elif int(b7_c.geom2)==object_gid:
            b7_other=int(b7_c.geom1)
        else:
            continue
        if b7_other not in b613_fixed_ids and b7_other not in b613_moving_ids:
            continue
        b7_f=np.zeros(6)
        mujoco.mj_contactForce(m,d,b7_ci,b7_f)
        b7_pairs.append({'contact':b7_c,'other':b7_other,
                         'force':abs(float(b7_f[0]))})
    b7_opposing_now=b7_valid_pair(b7_pairs,object_xyz,object_quaternion,
                                  b613_fixed_ids,b613_moving_ids,object_gid)
    b73_last_fixed_force=float(fixed_pad_force)
    b73_last_moving_force=float(moving_pad_force)
    if gripper_latched and b611_phase in ('HOLD','LIFT'):
        if not b7_opposing_now and b73_first_opposing_loss_step is None:
            b73_first_opposing_loss_step=step+1
        if not (fixed_hit and moving_hit) and b73_first_both_loss_step is None:
            b73_first_both_loss_step=step+1
    if b7_opposing_now:
        b7_pair_frames+=1
    if b7_stage=='CLOSE' and b7_opposing_now:
        b7_pair_streak+=1
    else:
        b7_pair_streak=0
'''
original=once(original,'    # B389.2: balanced bilateral force latch',geo+'\n    # B389.2: balanced bilateral force latch','GEOMETRY_GUARD')

# Replace native latch condition, preserving original baseline metrics as diagnostics.
old='''        balanced_now = (
            fixed_hit
            and moving_hit
            and min_force >= MIN_PAD_FORCE_N
            and force_ratio <= MAX_PAD_FORCE_RATIO
        )'''
new='''        balanced_now = (
            b7_stage == 'CLOSE'
            and b7_opposing_now
            and b7_pair_streak >= 2
            and fixed_hit and moving_hit
        )'''
original=once(original,old,new,'LATCH_GATE')
original=once(original,'STABLE_CONTACT_FRAMES = 3','STABLE_CONTACT_FRAMES = 1  # geometric gate already requires 2 consecutive valid frames','STABLE_COUNT')
original=once(original,'            gripper_latched = True','''            gripper_latched = True
            b7_stage='LATCHED'
            b7_latch_geometry_ok=True
            b7_closed_step=step+1''','SET_LATCH_STAGE')
# HOLD->LIFT additionally requires opposing contacts to persist, otherwise deny lifting.
original=once(original,'            if both_now:\n                b611_hold_frames += 1','''            if both_now and b7_opposing_now:
                b611_hold_frames += 1''','HOLD_GEOMETRY')
# no indefinite HOLD: if geometric condition ceases, ABORT after set number of frames
original=once(original,'            if b611_hold_frames >= B611_HOLD_FRAMES:', '''            if (step+1-gripper_latch_step)>=30 and b611_hold_frames<B611_HOLD_FRAMES:
                b611_phase='ABORT'
                b611_abort_reason='GEOMETRIC_CONTACT_NOT_STABLE'
            if b611_phase=='HOLD' and b611_hold_frames >= B611_HOLD_FRAMES:''','HOLD_TIMEOUT')
original=once(original, '    # B409.6.11: verify contacts before and during lift.\n    if gripper_latched:', '''    if relative_slip_mm is not None:
        b73_last_slip=float(relative_slip_mm)

    # B409.6.11: verify contacts before and during lift.
    if gripper_latched:''', 'SLIP_FEEDBACK')

# Append diagnostics to rows/report.
original=once(original,'        "b611_phase": b611_phase,','''        "b7_stage": b7_stage,
        "b73_jaw_extra_close_rad": float(b73_hold_close_total),
        "b73_last_fixed_force_N": float(b73_last_fixed_force),
        "b73_last_moving_force_N": float(b73_last_moving_force),
        "b7_opposing_contact": bool(b7_opposing_now),
        "b7_opposing_pair_streak": int(b7_pair_streak),
        "b611_phase": b611_phase,''','RECORD_DIAGNOSTICS')
original=once(original,'report["b611_phase"] = b611_phase','''report["b7_version"] = "B409.7.1_GEOMETRIC_ENTRY_GUARD"
report["b7_plan"] = b7_plan_best
report["b7_plan_candidates"] = b7_plan_candidates
report["b7_plan_ok"] = bool(b7_plan_ok)
report["b7_last_stage"] = b7_stage
report["b7_qualified_pair_frames"] = b7_pair_frames
report["b7_latch_geometry_ok"] = bool(b7_latch_geometry_ok)
report["b7_align_reached_step"] = b7_align_reached_step
report["b7_align_max_error_rad"] = b7_align_max_error_rad
report["b7_align_joint_error_deg"] = b7_align_joint_error_deg
report["b7_align_failure_joint"] = b7_align_failure_joint
report["b7_close_start_step"] = b7_close_start_step
report["b7_closed_step"] = b7_closed_step
report["b7_experiment_only"] = True
report["b611_phase"] = b611_phase''','REPORT_DIAGNOSTICS')


# B409.7.3 diagnostics from the new jaw feedback and HOLD contact history.
original=once(original, 'report["b7_version"] = "B409.7.1_GEOMETRIC_ENTRY_GUARD"', '''report["b73_hold_close_steps"] = b73_hold_close_steps
report["b73_jaw_extra_close_rad"] = b73_hold_close_total
report["b73_close_block_reason"] = b73_close_block_reason
report["b73_first_opposing_loss_step"] = b73_first_opposing_loss_step
report["b73_first_both_loss_step"] = b73_first_both_loss_step
report["b7_version"] = "B409.7.3_CONTACT_MAINTENANCE"''', 'REPORT_B73')

# Existing source's reported +2mm metadata is stale; update to actual chosen offset.
original=once(original,'"object_position_offset_local_mm": [0.0, 2.0, 0.0],', '"object_position_offset_local_mm": OBJECT_OFFSET_LOCAL_MM.tolist(),','FIX_METADATA')
# Disallow treating physical grasp as verified when plan/latch geometry fail.
original=once(original,'    b611_phase == "COMPLETE"\n', '    bool(b7_plan_ok)\n    and bool(b7_latch_geometry_ok)\n    and b611_phase == "COMPLETE"\n','SUCCESS_GATE')

summaries=[]
for offset,label in [(-4,'YM4'),(-2,'YM2')]:
    code=original
    code=once(code,'''OBJECT_OFFSET_LOCAL_MM = np.array(
    [0.0, -2.0, 0.0],''',f'''OBJECT_OFFSET_LOCAL_MM = np.array(\n    [0.0, {float(offset):.1f}, 0.0],''','OFFSET')
    dest=out/label/'EP56';dest.mkdir(parents=True,exist_ok=True)
    code,n=re.subn(r'^OUT = Path\("[^"]+"\)$',f'OUT = Path("{dest}")',code,count=1,flags=re.M)
    assert n==1,'OUT_PATCH_FAILED'
    code=once(code,'report_path = OUT / "B409_6_20_EP56.json"','report_path = OUT / "B409_7_3_EP56.json"','REPORT_FILENAME')
    compiled=out/f'B409_7_3_EP56_{label}.py'
    compile(code,str(compiled),'exec')
    compiled.write_text(code)
    print(f'GENERATED:{compiled}',flush=True)
    log=out/f'EP56_{label}.log'
    env=os.environ.copy();env.pop('HARDWARE_APPROVED',None);env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=expected
    with log.open('w') as f:
        status=subprocess.run([sys.executable,'-u',str(compiled)],env=env,cwd=root,stdout=f,stderr=subprocess.STDOUT).returncode
    report_file=dest/'B409_7_3_EP56.json'
    if status!=0 or not report_file.is_file():
        print(f'RUN_FAIL: {label}; status={status}',flush=True)
        print('\n'.join(log.read_text(errors='replace').splitlines()[-18:]),flush=True)
        summaries.append({'offset_y_mm':offset,'execution':'FAIL','log':str(log)})
        continue
    data=json.loads(report_file.read_text())
    r={'offset_y_mm':offset,'execution':'PASS' if data.get('finite') and len(data.get('records',[]))==359 else 'FAIL',
       'plan_feasible':data.get('b7_plan_ok'),'plan_error_mm':data.get('b7_plan',{}).get('cost'),
       'align_step':data.get('b7_align_reached_step'),'align_max_error_rad':data.get('b7_align_max_error_rad'),'align_joint_error_deg':data.get('b7_align_joint_error_deg'),'blocked_joint_index':data.get('b7_align_failure_joint'),'latch_step':data.get('gripper_latch_step'),
       'latch_geometry_ok':data.get('b7_latch_geometry_ok'),'jaw_extra_close_rad':data.get('b73_jaw_extra_close_rad'),'jaw_close_steps':data.get('b73_hold_close_steps'),'jaw_close_block':data.get('b73_close_block_reason'),'first_opposing_loss_step':data.get('b73_first_opposing_loss_step'),'first_both_loss_step':data.get('b73_first_both_loss_step'),'opposing_pair_frames':data.get('b7_qualified_pair_frames'),
       'object_rise_mm':data.get('b611_max_object_rise_mm'),'max_slip_mm':data.get('max_relative_slip_mm'),
       'phase':data.get('b611_phase'),'abort':data.get('b611_abort_reason'),
       'grasp_lift_verified':data.get('b611_guarded_lift_verified'),'report':str(report_file)}
    print('CASE:',json.dumps(r,ensure_ascii=False),flush=True)
    summaries.append(r)
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected, 'XML_CHANGED'
assert hashlib.sha256(src.read_bytes()).hexdigest()==source_hash, 'SOURCE_CHANGED'
result={'stage':'B409.7.3','cases':summaries,'scene_hash':expected,'source_modified':False,
        'xml_modified':False,'active_scale':0.0,'real_robot_connected':False,'torque_enabled':False,
        'grasp_lift_pass':sum(bool(r.get('grasp_lift_verified')) for r in summaries)}
path=out/'B409_7_3_FINAL.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('========== B409.7.3 FINAL ==========',flush=True)
print('CASES:',len(summaries),'EXECUTION_PASS:',sum(r['execution']=='PASS' for r in summaries),flush=True)
print('GRASP_LIFT_PASS:',result['grasp_lift_pass'],flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',path,flush=True)
