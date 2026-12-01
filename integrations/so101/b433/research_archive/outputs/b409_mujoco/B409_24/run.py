#!/usr/bin/env python3
"""B409.24 bounded multi-step detour search on an isolated MuJoCo branch.

Reuses B409.22 frozen EP18 simulation to reach its first stall.  Does NOT
execute chosen detours in the actual episode; source XML and controls unchanged.
Only examines robot-object contacts, so whole-scene clearance is NOT certified.
"""
import os,sys,json,hashlib,subprocess
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd();base=root/'outputs/b409_mujoco';out=base/'B409_24';out.mkdir(parents=True,exist_ok=True)
source=base/'B409_22/B409_22_EP18_LINESEARCH.py'
scene=base/'B409_4/scene_b409_bin1_physical.xml'
expected='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert source.is_file() and scene.is_file(), 'MISSING_B22_CHILD_OR_SCENE'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'XML_HASH_MISMATCH'
hash_source=hashlib.sha256(source.read_bytes()).hexdigest()
s=source.read_text()
# Avoid rewriting the original child and preserve B409.22 trace.
s=s.replace(str(base/'B409_22'),str(out))
needle='b22_decisions = []\n'
assert s.count(needle)==1,'INIT_ANCHOR_MISMATCH'
s=s.replace(needle,needle+'b24_scan = None\n',1)
needle='        if b22_selected is None:\n'
assert s.count(needle)==1,'STALL_ANCHOR_MISMATCH'
insert='''        # B409.24: look ahead three control frames along bounded alternate
        # commands, from the first stall. Branches are never enacted in d.
        if b24_scan is None and b21_step >= 96 and b22_selected_alpha == 0.0:
            b24_start_err=float(np.linalg.norm(b22_desired[:5]-b22_hold[:5]))
            b24_start_pos=np.array(d.geom_xpos[object_gid],dtype=float).copy()
            b24_state=np.zeros_like(b21_state)
            mujoco.mj_getState(m,d,b24_state,b21_state_spec)
            b24_branch=mujoco.MjData(m)
            b24_root={'state':b24_state,'score':b24_start_err,
                      'path':[],'last_q':np.array(d.qpos[qids],dtype=float).copy(),
                      'robot_contact':False,'max_drift_mm':0.0}
            b24_beam=[b24_root]
            b24_depth_stats=[]
            b24_all_contact=0
            b24_trials=0
            b24_directions=[]
            for b24_j in range(5):
                for b24_sign in (-1,1):
                    b24_delta=np.zeros(5);b24_delta[b24_j]=b24_sign*0.02
                    b24_directions.append((f'J{b24_j}_{"P" if b24_sign>0 else "M"}',b24_delta))
            for b24_i,b24_j in ((0,1),(0,3),(1,3),(2,4)):
                for b24_sign in (-1,1):
                    b24_delta=np.zeros(5);b24_delta[b24_i]=b24_sign*0.014
                    b24_delta[b24_j]=-b24_sign*0.014
                    b24_directions.append((f'PAIR{b24_i}_{b24_j}_{b24_sign}',b24_delta))
            # Follow-target also tests whether a detour permits returning
            # to a goal-directed command after the obstruction.
            b24_directions.append(('GOAL',None))
            for b24_depth in range(1,5):
                b24_next=[];b24_safe_count=0;b24_contacts=0
                for b24_node in b24_beam:
                    for b24_name,b24_delta in b24_directions:
                        b24_trials+=1
                        b24_trial=b24_node['last_q'].copy()
                        if b24_delta is None:
                            b24_trial[:5]+=(np.clip(b22_desired[:5]-b24_trial[:5],-0.02,0.02))
                        else:
                            b24_trial[:5]+=b24_delta
                        for b24_i in range(6):
                            b24_jid,b24_aid=int(jids[b24_i]),int(aids[b24_i])
                            if m.jnt_limited[b24_jid]:
                                b24_trial[b24_i]=np.clip(b24_trial[b24_i],*m.jnt_range[b24_jid])
                            if m.actuator_ctrllimited[b24_aid]:
                                b24_trial[b24_i]=np.clip(b24_trial[b24_i],*m.actuator_ctrlrange[b24_aid])
                        mujoco.mj_setState(m,b24_branch,b24_node['state'],b21_state_spec)
                        b24_branch.ctrl[:]=d.ctrl[:]
                        b24_branch.ctrl[aids]=b24_trial
                        mujoco.mj_forward(m,b24_branch)
                        b24_hit=False
                        b24_drift_max=b24_node['max_drift_mm']
                        for b24_sub in range(SUBSTEPS):
                            mujoco.mj_step(m,b24_branch)
                            b24_drift_max=max(b24_drift_max,float(np.linalg.norm(
                                b24_branch.geom_xpos[object_gid]-b24_start_pos)*1000))
                            for b24_ci in range(b24_branch.ncon):
                                b24_c=b24_branch.contact[b24_ci]
                                b24_g1,b24_g2=int(b24_c.geom1),int(b24_c.geom2)
                                if object_gid not in (b24_g1,b24_g2): continue
                                b24_other=b24_g2 if b24_g1==object_gid else b24_g1
                                if int(m.geom_bodyid[b24_other])!=0:
                                    b24_hit=True;break
                            if b24_hit:break
                        if b24_hit:
                            b24_contacts+=1;b24_all_contact+=1;continue
                        # A large spontaneous displacement also disqualifies.
                        if b24_drift_max>1.0:continue
                        b24_safe_count+=1
                        b24_out=np.zeros_like(b21_state)
                        mujoco.mj_getState(m,b24_branch,b24_out,b21_state_spec)
                        b24_actual=np.array(b24_branch.qpos[qids],dtype=float).copy()
                        b24_err=float(np.linalg.norm(b22_desired[:5]-b24_actual[:5]))
                        b24_next.append({'state':b24_out,'last_q':b24_actual,
                            'score':b24_err,'max_drift_mm':b24_drift_max,
                            'path':b24_node['path']+[b24_name]})
                # Deduplicate near-identical configurations; keep a bounded beam.
                b24_next.sort(key=lambda z:(z['score'],z['max_drift_mm']))
                b24_new=[]
                for b24_candidate in b24_next:
                    if all(np.linalg.norm(b24_candidate['last_q'][:5]-x['last_q'][:5])>0.003 for x in b24_new):
                        b24_new.append(b24_candidate)
                    if len(b24_new)>=8:break
                b24_beam=b24_new
                b24_depth_stats.append({'depth':b24_depth,'tested_safe':b24_safe_count,
                    'contact_rejected':b24_contacts,'beam_size':len(b24_beam),
                    'best_error_rad':round(b24_beam[0]['score'],6) if b24_beam else None})
                if not b24_beam:break
            b24_best=b24_beam[0] if b24_beam else None
            b24_scan={'first_stall_step':b21_step,'starting_target_error_rad':b24_start_err,
                'physics_frames_ahead':len(b24_depth_stats),'beam_width':8,
                'total_trials':b24_trials,'collision_rejections':b24_all_contact,
                'depth_stats':b24_depth_stats,
                'best_path':b24_best['path'] if b24_best else [],
                'best_target_error_rad':b24_best['score'] if b24_best else None,
                'best_progress_rad':b24_start_err-b24_best['score'] if b24_best else None,
                'best_max_object_drift_mm':b24_best['max_drift_mm'] if b24_best else None,
                'candidate_branches_executed_in_actual_sim':False,
                'robot_object_contact_checked_per_substep':True,
                'full_robot_environment_collision_checked':False,
                'full_path_to_grasp_verified':False}
            print('B409_24_BEAM:',json.dumps({k:v for k,v in b24_scan.items() if k!='depth_stats'}),flush=True)
'''
s=s.replace(needle,insert+needle,1)
child=out/'B409_24_EP18_LOOKAHEAD.py'
# generated child summary writes local JSON even if base child report has failures
s+='\n# B409.24 scan-only audit result\n'
s+=f"Path({str(out/'B409_24_BEAM.json')!r}).write_text(json.dumps(b24_scan,indent=2))\n"
compile(s,str(child),'exec');child.write_text(s)
print('B409.24 BUILD_PASS: YES; OFFLINE_BRANCH_SCAN_ONLY: YES',flush=True)
env=os.environ.copy();env.pop('HARDWARE_APPROVED',None)
env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=expected
log=out/'CHILD.log'
with log.open('w') as f:
    p=subprocess.run([sys.executable,'-u',str(child)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
if p.returncode:
    print('CHILD_FAIL:',p.returncode,'\n'.join(log.read_text(errors='replace').splitlines()[-30:]),flush=True)
    raise SystemExit(p.returncode)
scanfile=out/'B409_24_BEAM.json'
assert scanfile.is_file(),'BEAM_REPORT_MISSING'
scan=json.loads(scanfile.read_text())
assert scan and scan.get('first_stall_step') is not None,'STALL_NOT_FOUND'
assert hashlib.sha256(source.read_bytes()).hexdigest()==hash_source,'BASE_SOURCE_CHANGED'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==expected,'XML_CHANGED'
case={'execution':'PASS','first_stall_step':scan['first_stall_step'],
      'tested_branches':scan['total_trials'],'depth_stats':scan['depth_stats'],
      'best_path':scan['best_path'],'best_progress_rad':scan['best_progress_rad'],
      'best_max_object_drift_mm':scan['best_max_object_drift_mm'],
      'collision_rejections':scan['collision_rejections'],
      'detours_executed_in_actual_episode':False,
      'full_robot_environment_clearance_verified':False,
      'complete_grasp_verified':False}
final={'stage':'B409.24','case':case,'source_modified':False,'xml_modified':False,
       'active_scale':0.0,'hardware_connected':False,'torque_enabled':False}
output=out/'B409_24_FINAL.json';output.write_text(json.dumps(final,indent=2,ensure_ascii=False))
print('========== B409.24 FINAL ==========',flush=True)
print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',output,flush=True)
