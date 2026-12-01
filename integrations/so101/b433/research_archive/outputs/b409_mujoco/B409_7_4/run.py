#!/usr/bin/env python3
"""B409.7.4: extend already-bounded jaw feedback to LIFT; two offline cases."""
import os,sys,re,json,hashlib,subprocess
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'),'HARDWARE_APPROVED_MUST_BE_UNSET'
root=Path.cwd()
base=root/'outputs/b409_mujoco'
src=base/'B409_7_3'
out=base/'B409_7_4'
out.mkdir(parents=True,exist_ok=True)
scene=base/'B409_4/scene_b409_bin1_physical.xml'
EXPECTED='36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
assert hashlib.sha256(scene.read_bytes()).hexdigest()==EXPECTED,'SCENE_HASH_MISMATCH'
results=[]
for label,offset in [('YM4',-4),('YM2',-2)]:
    source=src/f'B409_7_3_EP56_{label}.py'
    base_result=src/label/'EP56/B409_7_3_EP56.json'
    assert source.is_file() and base_result.is_file(),f'MISSING_BASELINE_{label}'
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    s=source.read_text()
    old="if gripper_latched and b611_phase == 'HOLD':"
    assert s.count(old)==1,f'FEEDBACK_GATE_ANCHOR_MISMATCH:{label}:{s.count(old)}'
    s=s.replace(old,"if gripper_latched and b611_phase in ('HOLD','LIFT'):",1)
    # Same original per-step close cap, total cap, force ceiling, slip stop,
    # original independent ABORT gates; only extend eligible phase.
    assert 'B73_JAW_TOTAL_LIMIT_RAD = 0.040' in s
    assert 'B73_JAW_STEP_RAD = 0.0015' in s
    assert 'B611_MAX_SLIP_MM = 5.0' in s
    target=out/label/'EP56'
    target.mkdir(parents=True,exist_ok=True)
    s,n=re.subn(r'^OUT\s*=\s*Path\("[^"]+"\)$',f'OUT = Path("{target}")',s,count=1,flags=re.M)
    assert n==1,f'OUT_ANCHOR_MISMATCH_{label}'
    old_name='report_path = OUT / "B409_7_3_EP56.json"'
    assert s.count(old_name)==1
    s=s.replace(old_name,'''report["b74_mode"] = "BOUNDED_JAW_FEEDBACK_HOLD_AND_LIFT"
report["b74_contact_physics_modified"] = False
report["b74_original_slip_gate_unchanged"] = True
report_path = OUT / "B409_7_4_EP56.json"''',1)
    dst=out/f'B409_7_4_EP56_{label}.py'
    compile(s,str(dst),'exec');dst.write_text(s)
    env=os.environ.copy();env.pop('HARDWARE_APPROVED',None);env['ACTIVE_SCALE']='0.0';env['B386_EXPECTED_HASH']=EXPECTED
    log=out/f'{label}.log'
    print('RUN:',label,'OFFSET_Y_MM:',offset,flush=True)
    with log.open('w') as f:
        proc=subprocess.run([sys.executable,'-u',str(dst)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash,'SOURCE_CHANGED'
    report_path=target/'B409_7_4_EP56.json'
    if proc.returncode!=0 or not report_path.is_file():
        tail='\n'.join(log.read_text(errors='replace').splitlines()[-25:])
        print('FAIL:',label,'EXIT:',proc.returncode,'\n',tail,flush=True)
        results.append({'offset_y_mm':offset,'execution':'FAIL','log':str(log)})
        continue
    new=json.loads(report_path.read_text());old=json.loads(base_result.read_text())
    def m(d):
        rows=d.get('records',[])
        abort=next((r['step'] for r in rows if r.get('b611_phase')=='ABORT'),None)
        lift=next((r['step'] for r in rows if r.get('b611_phase')=='LIFT'),None)
        def valid(r):return abort is None or r.get('step',0)<abort
        before=[r for r in rows if valid(r)]
        slip=[(r.get('step'),r.get('relative_slip_mm')) for r in before if isinstance(r.get('relative_slip_mm'),(int,float))]
        first_slip5=next((step for step,val in slip if val>5.0),None)
        max_pre=max((val for _,val in slip),default=None)
        lift_both=sum(bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact')) for r in before if r.get('b611_phase')=='LIFT')
        return {'latch_step':d.get('gripper_latch_step'),'first_lift_step':lift,'first_abort_step':abort,'first_slip_over_5_step':first_slip5,'max_pre_abort_slip_mm':max_pre,
                'object_rise_mm':d.get('b611_max_object_rise_mm'),'max_reported_slip_mm':d.get('max_relative_slip_mm'),
                'jaw_extra_close_rad':d.get('b73_jaw_extra_close_rad'),'jaw_close_steps':d.get('b73_hold_close_steps'),
                'first_opposing_loss_step':d.get('b73_first_opposing_loss_step'),'first_both_loss_step':d.get('b73_first_both_loss_step'),
                'lift_both_frames_pre_abort':lift_both,'abort_reason':d.get('b611_abort_reason'),'phase':d.get('b611_phase'),
                'grasp_lift_verified':bool(d.get('b611_guarded_lift_verified'))}
    row={'offset_y_mm':offset,'execution':'PASS' if new.get('finite') is True and len(new.get('records',[]))==359 else 'FAIL',
         'baseline':m(old),'hold_and_lift_feedback':m(new),'report':str(report_path)}
    results.append(row)
    print('CASE:',json.dumps(row,ensure_ascii=False),flush=True)
assert hashlib.sha256(scene.read_bytes()).hexdigest()==EXPECTED,'XML_CHANGED'
summary={'stage':'B409.7.4','cases':results,'execution_pass':sum(r['execution']=='PASS' for r in results),
         'grasp_lift_pass':sum(bool(r.get('hold_and_lift_feedback',{}).get('grasp_lift_verified')) for r in results),
         'scene_sha256':EXPECTED,'original_source_modified':False,'xml_modified':False,'active_scale':0.0,'robot_connected':False,'torque_enabled':False}
p=out/'B409_7_4_FINAL.json';p.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('========== B409.7.4 FINAL ==========',flush=True)
print('CASES:',len(results),'EXECUTION_PASS:',summary['execution_pass'],'GRASP_LIFT_PASS:',summary['grasp_lift_pass'],flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',p,flush=True)
