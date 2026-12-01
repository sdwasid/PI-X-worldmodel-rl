#!/usr/bin/env python3
"""B409.21: offline-only predictive collision preflight for EP18 ALIGN.

No changes to original files or MuJoCo scene; no hardware. The trial is
intentionally a safety *diagnostic*, not a claimed successful grasp planner.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

assert os.getenv('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.getenv('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root = Path.cwd()
base = root / 'outputs/b409_mujoco'
out = base / 'B409_21'
out.mkdir(parents=True, exist_ok=True)
source = base / 'B409_15/B409_15_EP18.py'
scene = base / 'B409_4/scene_b409_bin1_physical.xml'
expected_scene = '36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert source.is_file() and scene.is_file(), 'MISSING_EP18_SCRIPT_OR_SCENE'
assert hashlib.sha256(scene.read_bytes()).hexdigest() == expected_scene, 'SCENE_HASH_MISMATCH'
source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
s = source.read_text()

# The guard validates the NEXT PHYSICS STEP on an independent MjData, while
# preserving the same XML, actuator saturation and 30-substep physics cadence.
# It rejects new unintended tip3->object contact before applying the command.
anchor = '    d.ctrl[aids] = ctrl\n\n    for _ in range(SUBSTEPS):\n        mujoco.mj_step(m, d)'
assert s.count(anchor) == 1, f'PHYSICS_ANCHOR_COUNT_{s.count(anchor)}'
loop = 'for step, action in enumerate(actions):'
assert s.count(loop) == 1, 'CONTROL_LOOP_ANCHOR_INVALID'
init = '''# B409.21: offline predictive collision gate. Never change source XML.
b21_first_blocked = None
b21_preflight_events = []
b21_hold_active = False
b21_hold_q = None
b21_object90 = None
b21_probe = mujoco.MjData(m)
b21_state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
b21_state = np.zeros(mujoco.mj_stateSize(m, b21_state_spec), dtype=float)
'''
s = s.replace(loop, init + '\n' + loop, 1)
patch = '''    # B409.21: collision preflight; applies ONLY at/after Step 90 in simulation.
    # This is a one-control-frame look-ahead. It never sets model contact
    # filtering or relaxes a force/slip threshold.
    b21_step = step + 1
    if b21_step == 90:
        b21_object90 = np.asarray(d.geom_xpos[object_gid],dtype=float).copy()
    if b21_step >= 90 and not b21_hold_active:
        mujoco.mj_getState(m,d,b21_state,b21_state_spec)
        mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
        b21_probe.ctrl[:] = d.ctrl[:]
        b21_probe.ctrl[aids] = ctrl
        mujoco.mj_forward(m,b21_probe)
        b21_first_contact = None
        b21_preview_max_force = 0.0
        for b21_sub in range(SUBSTEPS):
            mujoco.mj_step(m,b21_probe)
            for b21_ci in range(b21_probe.ncon):
                b21_c = b21_probe.contact[b21_ci]
                b21_g1,b21_g2 = int(b21_c.geom1),int(b21_c.geom2)
                if object_gid not in (b21_g1,b21_g2):
                    continue
                b21_other = b21_g2 if b21_g1==object_gid else b21_g1
                b21_body = int(m.geom_bodyid[b21_other])
                if b21_body == 0:
                    continue
                b21_name = mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,b21_other) or str(b21_other)
                b21_force = np.zeros(6,dtype=float)
                mujoco.mj_contactForce(m,b21_probe,b21_ci,b21_force)
                b21_n = float(np.linalg.norm(b21_force[:3]))
                b21_preview_max_force = max(b21_preview_max_force,b21_n)
                if b21_first_contact is None:
                    b21_first_contact = {'step':b21_step,'substep':b21_sub+1,
                        'geom':b21_name,'force_n':round(b21_n,5)}
        if b21_first_contact is not None:
            b21_hold_active = True
            b21_hold_q = np.asarray(d.qpos[qids],dtype=float).copy()
            b21_first_blocked = dict(b21_first_contact)
            b21_first_blocked['predicted_max_force_n'] = round(b21_preview_max_force,5)
            print('B409_21_PREVENTED_CONTACT:',json.dumps(b21_first_blocked),flush=True)
    if b21_hold_active:
        # Hold all joints after the first rejected command. Holding still
        # advances physics and is NOT a guarantee of zero passive motion.
        ctrl[:6] = b21_hold_q.copy()
        for b21_i in range(6):
            b21_jid,b21_aid=int(jids[b21_i]),int(aids[b21_i])
            if m.jnt_limited[b21_jid]:
                ctrl[b21_i] = np.clip(ctrl[b21_i],*m.jnt_range[b21_jid])
            if m.actuator_ctrllimited[b21_aid]:
                ctrl[b21_i] = np.clip(ctrl[b21_i],*m.actuator_ctrlrange[b21_aid])
    d.ctrl[aids] = ctrl
    b21_actual_max_force = 0.0
    b21_actual_contact_names = set()
    for b21_sub in range(SUBSTEPS):
        mujoco.mj_step(m, d)
        if 90 <= b21_step <= 120:
            for b21_ci in range(d.ncon):
                b21_c=d.contact[b21_ci]
                b21_g1,b21_g2=int(b21_c.geom1),int(b21_c.geom2)
                if object_gid not in (b21_g1,b21_g2):
                    continue
                b21_other=b21_g2 if b21_g1==object_gid else b21_g1
                if int(m.geom_bodyid[b21_other])==0:
                    continue
                b21_name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,b21_other) or str(b21_other)
                b21_force=np.zeros(6)
                mujoco.mj_contactForce(m,d,b21_ci,b21_force)
                b21_actual_max_force=max(b21_actual_max_force,float(np.linalg.norm(b21_force[:3])))
                b21_actual_contact_names.add(b21_name)
    if 90 <= b21_step <= 120:
        b21_pos=np.asarray(d.geom_xpos[object_gid],dtype=float)
        b21_preflight_events.append({'step':b21_step,
            'drift_from_step90_mm':float(np.linalg.norm(b21_pos-b21_object90)*1000),
            'hold_active':bool(b21_hold_active),
            'actual_object_contact_geoms':sorted(b21_actual_contact_names),
            'actual_max_contact_force_n':round(b21_actual_max_force,5)})'''
s=s.replace(anchor,patch,1)
# Generated child writes its own original-type report into B409_21/EP18.
s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{out/"EP18"}")',s,count=1,flags=re.M)
assert n==1,f'OUTPUT_PATH_ANCHOR_{n}'
s+='''\n# B409.21 auxiliary safety preflight result; original report not modified.
b21_path = Path(r"'''+str(out/'B409_21_GUARD_TRACE.json')+'''")
b21_path.write_text(json.dumps({'first_blocked':b21_first_blocked,
    'events':b21_preflight_events,'source':'B409_15_EP18',
    'simulation_only':True,'active_scale':0.0},indent=2))
print('B409_21_TRACE:',b21_path,flush=True)
'''
child=out/'B409_21_EP18_GUARDED.py'
compile(s,str(child),'exec')
child.write_text(s)
print('B409.21 BUILD_PASS: YES',flush=True)
print('B409.21 PLAN: EP18 preventive collision guard, not a grasp success claim',flush=True)
env=os.environ.copy();env.pop('HARDWARE_APPROVED',None)
env['ACTIVE_SCALE'] = '0.0'
env['B386_EXPECTED_HASH'] = expected_scene
log=out/'B409_21_CHILD.log'
with log.open('w') as f:
    res=subprocess.run([sys.executable,'-u',str(child)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
if res.returncode:
    print('CHILD_FAIL:',res.returncode,flush=True)
    print('\n'.join(log.read_text(errors='replace').splitlines()[-35:]),flush=True)
    raise SystemExit(res.returncode)
trace=out/'B409_21_GUARD_TRACE.json'
assert trace.is_file(),'MISSING_GUARD_TRACE'
data=json.loads(trace.read_text());rows=data['events']
assert len(rows)==31 and rows[-1]['step']==120,'SUBSTEP_TRACE_INCOMPLETE'
first=data['first_blocked']
original={'first_contact_step':96,'max_drift_mm':88.48264,
          'max_contact_force_n':19.80319}
case={'execution':'PASS','first_prevented_contact':first,
      'first_actual_contact_step':next((r['step'] for r in rows if r['actual_object_contact_geoms']),None),
      'max_actual_robot_force_n':round(max(r['actual_max_contact_force_n'] for r in rows),5),
      'max_object_drift_step90_to120_mm':round(max(r['drift_from_step90_mm'] for r in rows),5),
      'final_object_drift_mm':round(rows[-1]['drift_from_step90_mm'],5),
      'control_stopped':bool(first),
      'original_reference':original,'samples':len(rows)}
case['no_actual_robot_contact'] = case['first_actual_contact_step'] is None
case['drift_less_than_original'] = case['max_object_drift_step90_to120_mm'] < original['max_drift_mm']
assert hashlib.sha256(source.read_bytes()).hexdigest()==source_sha,'SOURCE_MODIFIED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected_scene,'XML_MODIFIED'
final={'stage':'B409.21','case':case,'source_sha256':source_sha,
       'xml_sha256':expected_scene,'original_source_modified':False,
       'xml_modified':False,'active_scale':0.0,
       'hardware_connected':False,'torque_enabled':False,
       'note':'A guard that stops a dangerous approach is not a complete grasp solution.'}
path=out/'B409_21_FINAL.json';path.write_text(json.dumps(final,indent=2,ensure_ascii=False))
print('========== B409.21 FINAL ==========',flush=True)
print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',path,flush=True)
