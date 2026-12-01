#!/usr/bin/env python3
"""B409.19: EP18 controlled freeze-versus-original ALIGN physics isolation.
Reads existing generated B409.15 EP18 simulation, creates two NEW offline cases.
Does not modify frozen inputs, disk XML, hardware or robot drivers.
"""
import os,sys,json,hashlib,subprocess,re
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'),'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd()
base=root/'outputs/b409_mujoco'
out=base/'B409_19';out.mkdir(parents=True,exist_ok=True)
source=base/'B409_15/B409_15_EP18.py'
scene=base/'B409_4/scene_b409_bin1_physical.xml'
old=base/'B409_15/EP18/B409_15_EP18.json'
assert all(x.is_file() for x in [source,scene,old]),'MISSING_INPUT_EP18_SCRIPT_OR_REPORT'
expected_hash='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected_hash,'SCENE_HASH_MISMATCH'
source_sha=hashlib.sha256(source.read_bytes()).hexdigest(); s0=source.read_text()
anchor='    d.ctrl[aids] = ctrl\n\n    for _ in range(SUBSTEPS):\n        mujoco.mj_step(m, d)'
assert s0.count(anchor)==1, f'CONTROL_STEP_ANCHOR_COUNT={s0.count(anchor)}'
assert 'for step, action in enumerate(actions):' in s0
assert 'indices = np.flatnonzero(eps == 18)' in s0
# Monitoring all physics substeps uses MuJoCo actual contact pairs, not only frame-end flags.
patch=r'''    # B409.19 isolated intervention; only applies to ARM/GIPPER motor commands.
    if step + 1 == 90:
        b19_hold_q = d.qpos[qids].copy()
    if B19_HOLD and 90 <= step + 1 <= 120:
        assert b19_hold_q is not None
        ctrl[:6] = b19_hold_q.copy()
        for _i in range(6):
            _aid = int(aids[_i]); _jid = int(jids[_i])
            if m.jnt_limited[_jid]:
                ctrl[_i] = np.clip(ctrl[_i], *m.jnt_range[_jid])
            if m.actuator_ctrllimited[_aid]:
                ctrl[_i] = np.clip(ctrl[_i], *m.actuator_ctrlrange[_aid])
    d.ctrl[aids] = ctrl

    b19_pre = np.asarray(d.geom_xpos[object_gid], dtype=float).copy()
    b19_robot_contacts = []
    b19_table_contacts = 0
    b19_max_robot_force = 0.0
    for _sub in range(SUBSTEPS):
        mujoco.mj_step(m, d)
        if 90 <= step+1 <= 120:
            for _ci in range(d.ncon):
                _c = d.contact[_ci]
                _g1,_g2=int(_c.geom1),int(_c.geom2)
                if object_gid not in (_g1,_g2):
                    continue
                _other = _g2 if _g1==object_gid else _g1
                _name = mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,_other) or str(_other)
                _body = mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[_other])) or ''
                _force = np.zeros(6,dtype=float)
                mujoco.mj_contactForce(m,d,_ci,_force)
                _val=float(np.linalg.norm(_force[:3]))
                if _body=='world' or 'table' in _name.lower() or 'floor' in _name.lower():
                    b19_table_contacts+=1
                else:
                    b19_max_robot_force=max(b19_max_robot_force,_val)
                    if len(b19_robot_contacts)<12:
                        b19_robot_contacts.append({'substep':_sub+1,'geom':_name,'body':_body,'force_n':round(_val,5)})
    if 85 <= step+1 <= 120:
        b19_now=np.asarray(d.geom_xpos[object_gid],dtype=float).copy()
        b19_events.append({'step':step+1,'object_xyz':b19_now.tolist(),
            'move_from_frame_start_mm':round(float(np.linalg.norm(b19_now-b19_pre)*1000),5),
            'cumulative_from_step90_mm':round(float(np.linalg.norm(b19_now-b19_object90)*1000),5)
              if b19_object90 is not None else None,
            'robot_contact_substeps':b19_robot_contacts,
            'max_robot_object_force_n':round(b19_max_robot_force,5),
            'table_contact_observations':b19_table_contacts})
    if step+1 == 90:
        b19_object90=np.asarray(d.geom_xpos[object_gid],dtype=float).copy()'''
for variant,hold in [('ORIGINAL',False),('HOLD',True)]:
    s=s0.replace(anchor,patch,1)
    s=s.replace('for step, action in enumerate(actions):',
        f'''B19_HOLD = {hold!r}\nb19_hold_q=None\nb19_object90=None\nb19_events=[]\nfor step, action in enumerate(actions):''',1)
    # Independent write-out after original report writing is complete.
    last='print("RESULT_JSON:", report_path)'
    # append at file end rather than change existing success evaluation
    s+='''\n# B409.19: additional controlled experiment diagnostics.\nb19_out=Path(r"'''+str(out/f'{variant}.json')+'''")\nb19_out.write_text(json.dumps({'variant':"'''+variant+'''",'hold_arm_step90_to120':B19_HOLD,
    'events':b19_events,'valid':bool(len(b19_events)==36)},indent=2))\nprint("B409_19_CASE:", b19_out, "EVENTS:",len(b19_events),flush=True)\n'''
    s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{out/variant}")',s,count=1,flags=re.M)
    assert n==1, f'OUT_SUBSTITUTION_{variant}'
    # REPORT basename unchanged, but its parent directory is new.
    script=out/f'EP18_{variant}.py'
    compile(s,str(script),'exec');script.write_text(s)
    print('RUN EP18',variant,flush=True)
    env=os.environ.copy();env.pop('HARDWARE_APPROVED',None);env['B386_EXPECTED_HASH']=expected_hash
    with (out/f'{variant}.log').open('w') as f:
        p=subprocess.run([sys.executable,'-u',str(script)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        print('RUN_FAIL:',variant,'EXIT:',p.returncode,'LOG_TAIL:', '\n'.join((out/f'{variant}.log').read_text(errors='replace').splitlines()[-20:]),flush=True)
        raise SystemExit(p.returncode)
    assert (out/f'{variant}.json').is_file(),f'CASE_REPORT_MISSING_{variant}'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==source_sha,'SOURCE_CHANGED'
    assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected_hash,'SCENE_CHANGED'

summary={}
for variant in ('ORIGINAL','HOLD'):
    d=json.loads((out/f'{variant}.json').read_text()); ev=d['events']
    assert len(ev)==36 and ev[-1]['step']==120,f'BAD_EVENT_COUNT_{variant}'
    active=[x for x in ev if 90<=x['step']<=120]
    start=next(x for x in ev if x['step']==90)
    p0=start['object_xyz']
    import math
    for r in active:
        r['drift_from_90_end_mm']=round(math.dist(r['object_xyz'],p0)*1000,5)
    moves=[r for r in active if r['drift_from_90_end_mm']>=0.5]
    contacts=[r for r in active if r['robot_contact_substeps']]
    summary[variant]={'first_object_move_step': moves[0]['step'] if moves else None,
        'first_robot_contact_step': contacts[0]['step'] if contacts else None,
        'max_object_drift_mm':max(x['drift_from_90_end_mm'] for x in active),
        'drift_step120_mm':active[-1]['drift_from_90_end_mm'],
        'robot_contact_steps':[x['step'] for x in contacts],
        'max_robot_contact_force_n':max(x['max_robot_object_force_n'] for x in active),
        'samples':len(active)}
    print('CASE:',json.dumps({'variant':variant,**summary[variant]},ensure_ascii=False),flush=True)
oldobj=json.loads(old.read_text())
oldrows=oldobj.get('records',[])
old90=next((r for r in oldrows if r.get('step')==90),None)
old120=next((r for r in oldrows if r.get('step')==120),None)
if old90 and old120:
    import math
    summary['original_unchanged_check']={'previous_step90_120_drift_mm':round(math.dist(old90['object_xyz'],old120['object_xyz'])*1000,5),
        'rerun_step90_120_drift_mm':summary['ORIGINAL']['drift_step120_mm']}
    summary['original_unchanged_check']['within_0p5mm']=abs(summary['original_unchanged_check']['previous_step90_120_drift_mm']-summary['original_unchanged_check']['rerun_step90_120_drift_mm'])<=0.5
result={'stage':'B409.19','comparison':summary,'frozen_source_sha256':source_sha,
    'scene_sha256':expected_hash,'original_source_modified':False,'scene_modified':False,
    'active_scale':0.0,'hardware_connected':False,'torque_enabled':False,
    'note':'A frame-end contact log does not prove absence of physics-substep collisions.'}
fn=out/'B409_19_FINAL.json';fn.write_text(json.dumps(result,indent=2,ensure_ascii=False))
print('========== B409.19 FINAL ==========',flush=True)
for k,v in summary.items():print(k,json.dumps(v,ensure_ascii=False),flush=True)
print('RESULT_JSON:',fn,flush=True)
