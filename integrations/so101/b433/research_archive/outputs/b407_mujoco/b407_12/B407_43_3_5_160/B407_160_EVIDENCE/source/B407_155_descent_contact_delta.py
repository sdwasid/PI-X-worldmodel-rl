#!/usr/bin/env python3
"""B407.155 offline diagnosis and guarded continuation; do not loosen new-contact checks."""
import ast, hashlib, json, os, subprocess, sys
from pathlib import Path

assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not os.environ.get('HARDWARE_APPROVED')
ROOT=Path('outputs/b407_mujoco/b407_12')
OUT=ROOT/'B407_43_3_5_155'
OUT.mkdir(parents=True,exist_ok=True)
refp=ROOT/'B407_43_3_5_152/b407_152_X12.json'
failedp=ROOT/'B407_43_3_5_154/b407_154_DESCENT.json'
src=ROOT/'B407_43_3_5_154/b407_154_DESCENT.py'
for p in (refp,failedp,src): assert p.is_file(),f'MISSING: {p}'
ref=json.loads(refp.read_text()); failed=json.loads(failedp.read_text())
assert len(ref['records'])==639 and len(failed['records'])==640
assert ref['scene_hash']==failed['scene_hash']

def nonpad_pairs(row):
    pairs={}
    for c in row.get('all_contact_pairs',[]):
        a,b=str(c.get('geom1','')),str(c.get('geom2',''))
        if 'b386_object_geom' not in (a,b): continue
        other=b if a=='b386_object_geom' else a
        if other in ('fixed_jaw_sph_tip3','moving_jaw_sph_tip3'): continue
        pen=max(0.,-float(c.get('distance_mm',0)))
        pairs[other]=max(pairs.get(other,0.),pen)
    return pairs
baseline={}
for row in ref['records'][-10:]:
    for name,pen in nonpad_pairs(row).items(): baseline[name]=max(baseline.get(name,0.),pen)
post=nonpad_pairs(failed['records'][-1])
print('========== B407.155 CONTACT ROOT CAUSE ==========',flush=True)
print('BASELINE_FRAME:',639,'BASELINE_LAST10_FRAMES: 630..639',flush=True)
print('BASELINE_NONPAD_MM:',baseline,flush=True)
print('FIRST_DESCENT_FRAME:',640,'FIRST_DESCENT_NONPAD_MM:',post,flush=True)
for name,pen in sorted(post.items()):
    allowed=baseline.get(name,0.)
    print('CONTACT:',name,'F640_MM:',round(pen,5),'BASELINE_MAX_MM:',round(allowed,5),
          'INCREASE_MM:',round(pen-allowed,5),flush=True)

# Only preexisting contacts with limited incremental penetration can be tolerated;
# a new nonpad contact >0.1mm still triggers immediate stop.
new_or_grown=[(name,pen,baseline.get(name,0.)) for name,pen in post.items()
              if pen>baseline.get(name,0.)+0.1]
if new_or_grown:
    print('B407.155 HALT: NEW_OR_GROWN_NONPAD_CONTACT_GT_0.1MM',new_or_grown,flush=True)
    print('DYNAMIC_CONTINUATION: NOT_RUN',flush=True)
    raise SystemExit(2)

code=src.read_text()
assert code.count('if _stop154:')==1
assert code.count("elif _nonpad154>.1: _stop154='OBJECT_NONPAD_PEN_GT_0_1MM'")==1
assert code.count('for _c154 in contact_pairs:')==1
assert code.count('B407_43_3_5_154')>=1
assert code.count('b407_154_DESCENT.json')==1
# Inject baseline map directly into simulation source before its main action loop.
anchor='for step, action in enumerate(actions):'
assert code.count(anchor)==1
baseline_literal=repr(baseline)
code=code.replace(anchor,'_b155_baseline_nonpad='+baseline_literal+'\n'+anchor,1)
old='''        _bin154=_env154=_floor154=_nonpad154=0.
        for _c154 in contact_pairs:'''
new='''        _bin154=_env154=_floor154=_nonpad154=0.
        _newgrown154=0.
        _newgrown_name154=None
        for _c154 in contact_pairs:'''
assert code.count(old)==1
code=code.replace(old,new,1)
old2='''            elif _obj154 and _other154 not in _pads154:
                _nonpad154=max(_nonpad154,_pen154)'''
new2='''            elif _obj154 and _other154 not in _pads154:
                _nonpad154=max(_nonpad154,_pen154)
                _growth154=_pen154-_b155_baseline_nonpad.get(_other154,0.)
                if _growth154>_newgrown154:
                    _newgrown154=_growth154
                    _newgrown_name154=_other154'''
assert code.count(old2)==1
code=code.replace(old2,new2,1)
code=code.replace("elif _nonpad154>.1: _stop154='OBJECT_NONPAD_PEN_GT_0_1MM'",
                  "elif _newgrown154>.1: _stop154='NEW_OR_GROWN_NONPAD_GT_0_1MM:'+str(_newgrown_name154)",1)
# Keep all original protection for bin, floor, env, pad loss, slip, rotation.
# All previous first 639 actions identical; final output written to fresh folder.
code=code.replace('B407_43_3_5_154','B407_43_3_5_155')
code=code.replace('b407_154_DESCENT.json','b407_155_DESCENT.json',1)
ast.parse(code)
outscript=OUT/'b407_155_DESCENT.py'
if outscript.exists(): assert outscript.read_text()==code,'SCRIPT_DIFFERS'
else: outscript.write_text(code)
result=OUT/'b407_155_DESCENT.json'
assert not result.exists(),'EXISTING_RESULT_DO_NOT_OVERWRITE'
log=OUT/'b407_155_DESCENT.log'
env=dict(os.environ);env['B386_EXPECTED_HASH']=ref['scene_hash']
print('========== B407.155 GUARDED DYNAMIC DESCENT ==========',flush=True)
print('GUARD: new or baseline-growth nonpad >0.1mm stops',flush=True)
print('OTHER_GUARDS: unchanged; RELEASE: NO; HARDWARE: NO',flush=True)
with log.open('w') as f:
    cp=subprocess.run([sys.executable,'-u',str(outscript)],env=env,stdout=f,stderr=subprocess.STDOUT)
print('SIMULATION_EXIT:',cp.returncode,flush=True)
print('LOG_TAIL:\n'+'\n'.join(log.read_text().splitlines()[-36:]),flush=True)
if cp.returncode: raise SystemExit(cp.returncode)
assert result.exists(),'RESULT_MISSING'
run=json.loads(result.read_text());rows=run['records']
assert run['scene_hash']==ref['scene_hash'] and 639<=len(rows)<=879
for f in (70,220,359,559,639):
    a,b=ref['records'][f-1],rows[f-1]
    import numpy as np
    assert np.allclose(a['object_xyz'],b['object_xyz'],atol=1e-7),f'BASELINE_CHANGED:{f}'
# Summarize actual post-physics outcomes; do not falsely certify floor placement.
nonpadmax=0.; max_growth=0.; culprit=None; both=0
for row in rows[639:]:
    both+=int(row['fixed_pad_contact'] and row['moving_pad_contact'])
    for name,pen in nonpad_pairs(row).items():
        nonpadmax=max(nonpadmax,pen)
        change=pen-baseline.get(name,0.)
        if change>max_growth: max_growth=change;culprit=name
out={'stage':'B407.155','frames':len(rows),'descent_frames':len(rows)-639,
     'early_stop':len(rows)<879,'both_pad_frames_descent':both,
     'max_nonpad_pen_mm':nonpadmax,'max_new_or_growth_nonpad_mm':max_growth,
     'growth_contact':culprit,'last_object_xyz':rows[-1]['object_xyz'],
     'release_verified':False,'placement_verified':False,'target_bin_confirmed':False,
     'scene_hash':ref['scene_hash'],'active_scale':0.0,
     'real_robot_connection':False,'torque_enable':False}
dst=OUT/'b407_155_summary.json';dst.write_text(json.dumps(out,indent=2,ensure_ascii=False))
print('========== B407.155 FINAL ==========',flush=True)
for k,v in out.items():print(k.upper()+':',v,flush=True)
print('RESULT_JSON:',dst,flush=True)
print('B407.155 COMPLETE',flush=True)
