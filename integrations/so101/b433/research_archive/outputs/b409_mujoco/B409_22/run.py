#!/usr/bin/env python3
"""B409.22 offline safe command line-search versus frozen B409.21 guard.
Generated child only; the parent source/XML are never modified.
This is a limited local safe-step test, NOT a full collision-free path planner.
"""
import os, sys, hashlib, subprocess, json, re
from pathlib import Path
assert os.getenv('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.getenv('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd(); base=root/'outputs/b409_mujoco'; out=base/'B409_22'; out.mkdir(parents=True,exist_ok=True)
source=base/'B409_21/B409_21_EP18_GUARDED.py'
scene=base/'B409_4/scene_b409_bin1_physical.xml'
expected='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert source.is_file() and scene.is_file(), 'MISSING_B409_21_GUARDED_SOURCE_OR_SCENE'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'SCENE_HASH_MISMATCH'
sourcehash=hashlib.sha256(source.read_bytes()).hexdigest()
s=source.read_text()
# Replace fixed permanent stop with a bounded preflight among interpolated joint targets.
start='    if b21_step >= 90 and not b21_hold_active:\n'
end='    d.ctrl[aids] = ctrl\n'
a=s.index(start);b=s.index(end,a)
replace='''    # B409.22: local line-search along the original command. Predict every
    # physics substep, reject any robot-object contact, no force masking.
    if b21_step >= 90:
        b22_hold=np.asarray(d.qpos[qids],dtype=float).copy()
        b22_desired=np.asarray(ctrl[:6],dtype=float).copy()
        b22_selected=None
        b22_selected_alpha=None
        b22_rejection=[]
        for b22_alpha in (1.0,0.75,0.50,0.25,0.10,0.0):
            b22_trial=b22_hold + b22_alpha*(b22_desired-b22_hold)
            for b22_i in range(6):
                b22_jid,b22_aid=int(jids[b22_i]),int(aids[b22_i])
                if m.jnt_limited[b22_jid]:
                    b22_trial[b22_i]=np.clip(b22_trial[b22_i],*m.jnt_range[b22_jid])
                if m.actuator_ctrllimited[b22_aid]:
                    b22_trial[b22_i]=np.clip(b22_trial[b22_i],*m.actuator_ctrlrange[b22_aid])
            mujoco.mj_getState(m,d,b21_state,b21_state_spec)
            mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
            b21_probe.ctrl[:]=d.ctrl[:]
            b21_probe.ctrl[aids]=b22_trial
            mujoco.mj_forward(m,b21_probe)
            b22_collision=None
            for b22_sub in range(SUBSTEPS):
                mujoco.mj_step(m,b21_probe)
                for b22_ci in range(b21_probe.ncon):
                    b22_c=b21_probe.contact[b22_ci]
                    b22_g1,b22_g2=int(b22_c.geom1),int(b22_c.geom2)
                    if object_gid not in (b22_g1,b22_g2):
                        continue
                    b22_other=b22_g2 if b22_g1==object_gid else b22_g1
                    if int(m.geom_bodyid[b22_other])==0:
                        continue
                    b22_name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,b22_other) or str(b22_other)
                    b22_force=np.zeros(6)
                    mujoco.mj_contactForce(m,b21_probe,b22_ci,b22_force)
                    b22_collision={'step':b21_step,'substep':b22_sub+1,'geom':b22_name,
                        'force_n':round(float(np.linalg.norm(b22_force[:3])),5)}
                    break
                if b22_collision is not None:break
            if b22_collision is None:
                b22_selected=b22_trial
                b22_selected_alpha=float(b22_alpha)
                break
            b22_rejection.append({'alpha':b22_alpha,**b22_collision})
        if b22_rejection and b21_first_blocked is None:
            b21_first_blocked=dict(b22_rejection[0])
        if b22_selected is None:
            b21_hold_active=True
            b21_hold_q=b22_hold.copy()
            b22_selected=b22_hold.copy()
            b22_selected_alpha=None
        else:
            b21_hold_active=False
            b21_hold_q=None
        ctrl[:6]=b22_selected
        if 90<=b21_step<=120:
            b22_decisions.append({'step':b21_step,'alpha':b22_selected_alpha,
                'rejected':b22_rejection,'actual_q':b22_hold.tolist(),
                'desired_q':b22_desired.tolist(),'selected_q':b22_selected.tolist()})
'''
s=s[:a]+replace+s[b:]
# Ensure state initialization and logging available before the episode control loop.
needle='b21_preflight_events = []\n'
assert s.count(needle)==1,'B22_DECISION_LIST_ANCHOR'
s=s.replace(needle,needle+'b22_decisions = []\n',1)
# Derived report has separate destination. Do not overwrite B409.21 trace.
old='b21_path = Path(r"'+str(base/'B409_21/B409_21_GUARD_TRACE.json')+'")'
new='b21_path = Path(r"'+str(out/'B409_22_GUARD_TRACE.json')+'")'
assert s.count(old)==1,'B22_TRACE_PATH_ANCHOR'
s=s.replace(old,new,1)
needle="'events':b21_preflight_events,'source':'B409_15_EP18',"
assert s.count(needle)==1,'B22_TRACE_FIELDS_ANCHOR'
s=s.replace(needle,"'events':b21_preflight_events,'decisions':b22_decisions,'source':'B409_15_EP18',",1)
s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{out/"EP18"}")',s,count=1,flags=re.M)
assert n==1,'B22_EP_REPORT_PATH_ANCHOR'
child=out/'B409_22_EP18_LINESEARCH.py';compile(s,str(child),'exec');child.write_text(s)
print('B409.22 BUILD_PASS: YES',flush=True)
print('B409.22 TEST: LOCAL COMMAND LINE-SEARCH WITH SUBSTEP COLLISION VETO; NOT FULL PATH PLAN',flush=True)
env=os.environ.copy();env.pop('HARDWARE_APPROVED',None);env['B386_EXPECTED_HASH']=expected;env['ACTIVE_SCALE']='0.0'
log=out/'CHILD.log'
with log.open('w') as f:
    proc=subprocess.run([sys.executable,'-u',str(child)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
if proc.returncode:
    print('CHILD_FAIL:',proc.returncode,'\n'.join(log.read_text(errors='replace').splitlines()[-40:]),flush=True)
    raise SystemExit(proc.returncode)
trace=out/'B409_22_GUARD_TRACE.json';assert trace.is_file(),'MISSING_B409_22_TRACE'
d=json.loads(trace.read_text()); rows=d['events']; dec=d['decisions']
assert len(rows)==31 and len(dec)==31,'TRACE_LEN_MISMATCH'
from collections import Counter
selected=Counter(str(z['alpha']) for z in dec)
case={'execution':'PASS','first_rejected_command':d['first_blocked'],
      'selected_alpha_counts':dict(selected),
      'first_actual_contact_step':next((r['step'] for r in rows if r['actual_object_contact_geoms']),None),
      'max_actual_robot_force_n':round(max(r['actual_max_contact_force_n'] for r in rows),5),
      'max_object_drift_mm':round(max(r['drift_from_step90_mm'] for r in rows),5),
      'step120_drift_mm':round(rows[-1]['drift_from_step90_mm'],5),
      'full_steps_accepted':selected.get('1.0',0),'reduced_steps_accepted':sum(1 for z in dec if z['alpha'] is not None and z['alpha']<1.0),
      'no_safe_candidate_steps':selected.get('None',0),
      'note':'Collision-free local command interpolation is not a collision-free global path.'}
assert hashlib.sha256(source.read_bytes()).hexdigest()==sourcehash,'SOURCE_MODIFIED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'SCENE_MODIFIED'
result={'stage':'B409.22','case':case,'source_sha256':sourcehash,'xml_sha256':expected,
        'original_source_modified':False,'xml_modified':False,'active_scale':0.0,'robot_connected':False,'torque_enabled':False}
outpath=out/'B409_22_FINAL.json';outpath.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('========== B409.22 FINAL ==========',flush=True)
print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',outpath,flush=True)
