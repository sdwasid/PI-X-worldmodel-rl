"""Simulation-only recorded grasp candidate screening and placement.
No new grasp synthesis or learned language routing.
"""
import os, ast, json, hashlib, types, time, traceback, zipfile
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares, lsq_linear
assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/'B421_05_2'; OUT.mkdir(exist_ok=True)
MAX_SECONDS=180.; MAX_PROBES=30000; MAX_COMMITS=1500
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
for rel,h in {
'B421_04_10/run.py':'3691a5de2b0bd313d637cf624d3ef20c4ddb588846b5b1b1a7202a5f13442fcf',
'B421_04_7/run.py':'66c076e1dbeef988f268641efdbd33fb716e5b8d6d5c783462b9f850472de4d6',
'B421_04_7/B421_04_7_FINAL.json':'2a006ac68601db8783d0c75b11cc932063e9e8d9de979fff990db1958a852b5c',
'B421_04_7/EP18_right_CONTAINED_LOWER_placement_trace.json':'12c047d6638a419075376508e8959a9ee4bd94191eeeeb762707b505ccf0ed5b'}.items():
    p=B/rel; assert sha(p)==h,rel; protected[p]=h
# Import the same definitions as the preceding placement experiment.
p=B/'B411_02/run.py'; text=p.read_text(); anchor="\nsummary={'stage':'B411.02'"; assert text.count(anchor)==1
old=types.ModuleType('b421_grasp_defs'); exec(compile(text.split(anchor)[0],str(p),'exec'),old.__dict__)
protected.update(old.protected)
for snap,trace in old.CFG.values():
    for rel in (snap,trace): protected[B/rel]=sha(B/rel)
# Only extract the existing placement function, leaving historical entry points untouched.
src=(B/'B421_04_10/run.py').read_text(); tree=ast.parse(src)
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='place')
s=ast.get_source_segment(src,fn)
s=s.replace('def place(c,direction,route,deadline):','def place(c,direction,route,deadline,mode="screen", supplied_plan=None):',1)
a=s.index("        parent_report=B/'B421_04_5/B421_04_5_FINAL.json'")
b=s.index("        row['target_floor_geometry']",a)
s=s[:a]+'''        plan=global_plan() if supplied_plan is None else supplied_plan
        row['global_plan']=plan
        row['geometric_plan_pass']=True
        if mode=='screen':
            row['status']='GEOMETRIC_PROXY_PASS'
            return row
'''+s[b:]
a=s.index("        if route!='CONTAINED_LOWER':",s.index("        row['target_floor_geometry']"))
b=s.index("        assert target_supported(d) and inside(d)",a)
s=s[:a]+'''        transition('JOINT_CLEARANCE_TRANSFER_LOWER_SEARCH')
        search_dynamic_path(list(enumerate(plan)))
'''+s[b:]
# Unique output per replay candidate.
s=s.replace("EP{c.ep}_{direction}_{route}_placement_trace.json","{c.candidate_id}_{direction}_{route}_{mode}_placement_trace.json")
compile(s,'placement_extracted','exec'); exec(s,globals()); (OUT/'placement_extracted.py').write_text(s)
summary=dict(stage='B421.05.2',scope='recorded grasp experience selection; left only; symbolic goal, not autonomous VLA',active_scale=0.,hardware=False,candidates=[],replay=[],dynamic=[],status='STARTED')
def save():
    p=OUT/'B421_05_2_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
kind=mujoco.mjtState.mjSTATE_INTEGRATION
def snapshot(c):
    s=np.empty(mujoco.mj_stateSize(c.m,kind)); mujoco.mj_getState(c.m,c.d,s,kind); return s
def restore(c,s):
    mujoco.mj_setState(c.m,c.d,s,kind); mujoco.mj_forward(c.m,c.d)
try:
    feasible=[]
    for ep in (18,37):
        rr=dict(ep=ep,status='STARTED'); summary['replay'].append(rr)
        try:
            c=old.Case(ep); c.ref_rotation=c.d.geom_xmat[c.w.fid].copy()
            checkpoints={}; max_error=0.; max_slip=0.
            for i in range(c.start,len(c.rows)):
                c.advance(c.d,c.targets[i]); ok,f,slip,support=c.check(c.d,i)
                err=float(np.max(np.abs(c.d.qpos[c.q]-np.asarray(c.rows[i]['q'])))); max_error=max(max_error,err); max_slip=max(max_slip,slip)
                assert ok and err<1e-5, f'REPLAY_REJECT_{i}_force={f}_slip={slip}_error={err}'
                lift=float(c.d.geom_xpos[c.obj,2]-c.z0)
                if lift>=.05 and not support:
                    if 'first50' not in checkpoints: checkpoints['first50']=(i,snapshot(c),lift)
                    checkpoints['last']=(i,snapshot(c),lift)
            rr.update(status='PASS',max_q_error_rad=max_error,max_slip_mm=max_slip,checkpoints=list(checkpoints))
            used=set()
            for label,(i,state,lift) in checkpoints.items():
                if i in used: continue
                used.add(i); c.candidate_id=f'EP{ep}_{label}'; restore(c,state)
                for route in ('GLOBAL_DIRECT','GLOBAL_VIA'):
                    restore(c,state); start=time.monotonic(); print('SCREEN',c.candidate_id,route,flush=True)
                    result=place(c,'left',route,start+MAX_SECONDS)
                    result.update(candidate=c.candidate_id,ep=ep,replay_step=i,lift_mm=lift*1000,seconds=time.monotonic()-start)
                    summary['candidates'].append(result); save()
                    print('SCREEN_RESULT',c.candidate_id,route,result.get('status'),result.get('reason'),flush=True)
                    if result.get('geometric_plan_pass'):
                        plan=result['global_plan']; margin=min(x['min_joint_margin_rad'] for x in plan); angle=max(x['orientation_deg'] for x in plan)
                        result.update(plan_min_margin_rad=margin,plan_max_angle_deg=angle)
                        feasible.append((margin,-angle,c,state.copy(),c.candidate_id,route,plan))
                        break
        except Exception as exc:
            rr.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc()); traceback.print_exc()
        save()
    # At most two distinct candidate states, ranked by geometric margin and orientation.
    feasible.sort(key=lambda x:(x[0],x[1]),reverse=True)
    for margin,angle,c,state,cid,route,plan in feasible[:2]:
        restore(c,state); c.candidate_id=cid; start=time.monotonic()
        print('DYNAMIC',cid,route,flush=True)
        result=place(c,'left',route,start+MAX_SECONDS,mode='execute',supplied_plan=plan)
        result.update(candidate=cid,ep=c.ep,seconds=time.monotonic()-start)
        summary['dynamic'].append(result); save()
        if result['placement_pass']: break
    summary['geometry_pass_count']=sum(bool(x.get('geometric_plan_pass')) for x in summary['candidates'])
    summary['current_left_pass']=any(x.get('placement_pass') for x in summary['dynamic'])
    summary['status']='LEFT_PASS' if summary['current_left_pass'] else 'BOUNDED_BATCH_COMPLETE'
except Exception as exc:
    summary.update(status='BLOCKED',error=repr(exc),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    summary['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items()); save()
    print('FINAL',summary['status'],'GEOMETRY',summary.get('geometry_pass_count'),'LEFT',summary.get('current_left_pass'),'FROZEN',summary['frozen_unchanged'],flush=True)
    assert summary['frozen_unchanged']
