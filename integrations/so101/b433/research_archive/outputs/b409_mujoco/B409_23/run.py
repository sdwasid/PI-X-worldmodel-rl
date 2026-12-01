#!/usr/bin/env python3
"""B409.23 offline first-stall detour probing; NEVER executes detours on robot.
Uses the existing B409.22 simulation child as baseline and patches only a generated copy.
"""
import os,sys,json,hashlib,subprocess,re
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'),'UNSET_HARDWARE_APPROVED'
root=Path.cwd(); base=root/'outputs/b409_mujoco'; out=base/'B409_23'; out.mkdir(parents=True,exist_ok=True)
source=base/'B409_22/B409_22_EP18_LINESEARCH.py'; scene=base/'B409_4/scene_b409_bin1_physical.xml'
expected='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert source.is_file() and scene.is_file(),'MISSING_BASELINE_EP18_OR_SCENE'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'SCENE_HASH_MISMATCH'
sourcehash=hashlib.sha256(source.read_bytes()).hexdigest(); s=source.read_text()
s=s.replace(str(base/'B409_22'), str(out))
needle='b22_decisions = []\n'; assert s.count(needle)==1,'B23_INIT_ANCHOR'
s=s.replace(needle,needle+'b23_scans = []\nb23_scanned = False\n',1)
needle='        if b22_selected is None:\n';assert s.count(needle)==1,'B23_SCAN_ANCHOR'
insert='''        # B409.23: at FIRST stall, probe alternative single-frame joint detours.
        # The scanned detours are NOT executed; this is discovery, not a planner.
        if not b23_scanned and b21_step >= 96 and b22_selected_alpha == 0.0:
            b23_scanned=True
            b23_original_err=float(np.linalg.norm(b22_desired[:5]-b22_hold[:5]))
            b23_candidates=[]
            b23_directions=[]
            for b23_j in range(5):
                for b23_sign in (-1,1):
                    b23_v=np.zeros(5); b23_v[b23_j]=0.02*b23_sign
                    b23_directions.append((f'J{b23_j}_{"PLUS" if b23_sign>0 else "MINUS"}',b23_v))
            for b23_i,b23_j in ((0,1),(0,3),(1,3),(2,4)):
                for b23_sign in (-1,1):
                    b23_v=np.zeros(5);b23_v[b23_i]=0.014*b23_sign;b23_v[b23_j]=-0.014*b23_sign
                    b23_directions.append((f'PAIR{b23_i}_{b23_j}_{b23_sign:+d}',b23_v))
            for b23_name,b23_delta in b23_directions:
                b23_trial=b22_hold.copy()
                b23_trial[:5]+=b23_delta
                for b23_i in range(6):
                    b23_jid,b23_aid=int(jids[b23_i]),int(aids[b23_i])
                    if m.jnt_limited[b23_jid]:
                        b23_trial[b23_i]=np.clip(b23_trial[b23_i],*m.jnt_range[b23_jid])
                    if m.actuator_ctrllimited[b23_aid]:
                        b23_trial[b23_i]=np.clip(b23_trial[b23_i],*m.actuator_ctrlrange[b23_aid])
                mujoco.mj_getState(m,d,b21_state,b21_state_spec)
                mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
                b21_probe.ctrl[:]=d.ctrl[:]
                b21_probe.ctrl[aids]=b23_trial
                mujoco.mj_forward(m,b21_probe)
                b23_first=None;b23_max_force=0.0
                for b23_sub in range(SUBSTEPS):
                    mujoco.mj_step(m,b21_probe)
                    for b23_ci in range(b21_probe.ncon):
                        b23_c=b21_probe.contact[b23_ci]
                        b23_g1,b23_g2=int(b23_c.geom1),int(b23_c.geom2)
                        if object_gid not in (b23_g1,b23_g2):continue
                        b23_other=b23_g2 if b23_g1==object_gid else b23_g1
                        if int(m.geom_bodyid[b23_other])==0:continue
                        b23_force=np.zeros(6)
                        mujoco.mj_contactForce(m,b21_probe,b23_ci,b23_force)
                        b23_f=float(np.linalg.norm(b23_force[:3]))
                        b23_max_force=max(b23_max_force,b23_f)
                        if b23_first is None:
                            b23_first={'substep':b23_sub+1,'geom':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,b23_other) or str(b23_other)}
                b23_pred_err=float(np.linalg.norm(np.asarray(b21_probe.qpos[qids][:5])-b22_desired[:5]))
                b23_candidate={'name':b23_name,'safe_one_frame':b23_first is None,
                    'first_contact':b23_first,'max_contact_force_n':round(b23_max_force,5),
                    'target_error_before_rad':round(b23_original_err,6),
                    'target_error_after_rad':round(b23_pred_err,6),
                    'predicted_progress_rad':round(b23_original_err-b23_pred_err,6),
                    'trial_control_rad':[round(float(x),6) for x in b23_trial]}
                b23_candidates.append(b23_candidate)
            b23_scans.append({'step':b21_step,'tested':len(b23_candidates),
                'candidates':b23_candidates,'detours_executed':False})
            print('B409_23_STALL_SCAN_STEP:',b21_step,
                  'SAFE:',sum(x['safe_one_frame'] for x in b23_candidates),
                  'SAFE_PROGRESS:',sum(x['safe_one_frame'] and x['predicted_progress_rad']>1e-4 for x in b23_candidates),flush=True)
'''
s=s.replace(needle,insert+needle,1)
# Redirect the generated child's original-type summary to unique directory.
old=f'OUT = Path("{base/"B409_22"/"EP18"}")'
new=f'OUT = Path("{out/"EP18"}")'
if old in s: s=s.replace(old,new,1)
child=out/'B409_23_EP18_PROBE.py';compile(s,str(child),'exec');child.write_text(s)
# Add diagnostic at the end of the child (only if successful simulation completes).
with child.open('a') as f:
 f.write('\n# Offline B409.23 alternative-waypoint probe result\n')
 f.write(f'b23_path = Path({str(out/"B409_23_SCAN.json")!r})\n')
 f.write("b23_path.write_text(json.dumps({'scans':b23_scans,'detours_executed':False,'source':'B409_22'},indent=2))\n")
 f.write("print('B409_23_SCAN_JSON:', b23_path,flush=True)\n")
compile(child.read_text(),str(child),'exec')
print('B409.23 BUILD_PASS: YES; DETOURS_EXECUTED: NO',flush=True)
env=os.environ.copy();env.pop('HARDWARE_APPROVED',None);env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=expected
log=out/'CHILD.log'
with log.open('w') as f: proc=subprocess.run([sys.executable,'-u',str(child)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
if proc.returncode:
 print('CHILD_FAIL:',proc.returncode,'\n'.join(log.read_text(errors='replace').splitlines()[-30:]),flush=True);raise SystemExit(proc.returncode)
scanpath=out/'B409_23_SCAN.json';assert scanpath.is_file(),'SCAN_REPORT_MISSING'
d=json.loads(scanpath.read_text());scans=d['scans'];assert len(scans)==1,'EXPECTED_ONE_STALL_SCAN'
rows=scans[0]['candidates'];safe=[c for c in rows if c['safe_one_frame']]
progress=sorted([c for c in safe if c['predicted_progress_rad']>0.0001],key=lambda c:-c['predicted_progress_rad'])
case={'execution':'PASS','first_stall_step':scans[0]['step'],'tested':len(rows),
      'one_frame_safe_candidates':len(safe),'safe_with_positive_target_progress':len(progress),
      'best_safe_progress_candidates':progress[:6],
      'one_frame_scan_only':True,'detours_executed':False,
      'full_route_verified':False,'grasp_success_verified':False}
assert hashlib.sha256(source.read_bytes()).hexdigest()==sourcehash,'BASELINE_CHANGED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'XML_CHANGED'
final={'stage':'B409.23','case':case,'source_modified':False,'xml_modified':False,'active_scale':0.0,
       'hardware_connected':False,'torque_enabled':False}
path=out/'B409_23_FINAL.json';path.write_text(json.dumps(final,indent=2,ensure_ascii=False))
print('========== B409.23 FINAL ==========',flush=True)
print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',path,flush=True)
