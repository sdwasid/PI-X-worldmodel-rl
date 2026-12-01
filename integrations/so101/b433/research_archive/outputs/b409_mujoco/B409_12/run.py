#!/usr/bin/env python3
"""B409.12 read-only diagnosis of already-produced B409.9/B409.11 logs.
Does not import MuJoCo, change source or simulate. ACTIVE_SCALE must stay zero.
"""
import os, json, math, statistics
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE_MUST_BE_ZERO'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED_MUST_BE_UNSET'
base = Path.cwd() / 'outputs/b409_mujoco'
out = base / 'B409_12'
out.mkdir(parents=True,exist_ok=True)

def safe3(x):
    try:
        v=[float(a) for a in x]
        return v if len(v)==3 and all(math.isfinite(a) for a in v) else None
    except (ValueError, TypeError): return None

def distance(a,b):
    x,y=safe3(a),safe3(b)
    return None if x is None or y is None else round(math.dist(x,y)*1000,3)

def vec(a,b):
    x,y=safe3(a),safe3(b)
    return None if x is None or y is None else [round((k-j)*1000,3) for j,k in zip(x,y)]

def maximum_abs(v):
    try: return round(max(abs(float(a)) for a in v),3)
    except (ValueError, TypeError): return None

def nearest_row(rows,step):
    return min(rows,key=lambda r:abs(int(r.get('step',0))-step))

def inspect(ep,kind):
    if kind=='BASE':
        path=base/'B409_9'/f'EP{ep:02d}'/f'B409_9_EP{ep:02d}.json'
    else:
        path=base/'B409_11'/f'EP{ep:02d}_{kind}'/f'B409_11_EP{ep:02d}_{kind}.json'
    if not path.is_file():
        return {'episode':ep,'variant':kind,'error':f'MISSING:{path}'}
    d=json.loads(path.read_text()); rows=d.get('records',[])
    if not rows:return {'episode':ep,'variant':kind,'error':'NO_ROWS'}
    close=[r for r in rows if r.get('b7_stage')=='CLOSE']
    align=[r for r in rows if r.get('b7_stage')=='ALIGN']
    at=close[-1] if close else (align[-1] if align else rows[-1])
    key_steps=[90,120,150,180,210,220,240,260,300,359]
    snaps=[]
    for step in key_steps:
        r=nearest_row(rows,step)
        obj=r.get('object_xyz')
        f=r.get('b620_fixed_pad_xyz');m=r.get('b620_moving_pad_xyz')
        ratio=r.get('actuator_force_limit_ratio')
        snaps.append({'step':r.get('step'),'stage':r.get('b7_stage'),'phase':r.get('b611_phase'),
            'object_to_fixed_center_mm':distance(obj,f),'object_to_moving_center_mm':distance(obj,m),
            'fixed_rel_object_mm':vec(obj,f),'moving_rel_object_mm':vec(obj,m),
            'finger_center_separation_mm':distance(f,m),'jaw_gap_mm':r.get('jaw_gap_mm'),
            'fixed_hit':bool(r.get('fixed_pad_contact')),'moving_hit':bool(r.get('moving_pad_contact')),
            'opposing_hit':bool(r.get('b7_opposing_contact')),
            'joint_err_deg':r.get('tracking_error_deg'),
            'max_abs_joint_err_deg':maximum_abs(r.get('tracking_error_deg')),
            'actuator_force_limit_ratio':ratio,
            'actuator_force_limited':r.get('actuator_force_limited'),
            'contact_geoms_top':sorted([(c.get('geom'),c.get('body'),c.get('normal_force_N')) for c in r.get('contacts',[]) if isinstance(c,dict)], key=lambda t: -(float(t[2]) if isinstance(t[2],(int,float)) else 0))[:4]})
    track=[]
    for r in (close or align):
        ee=r.get('tracking_error_deg')
        if isinstance(ee,list) and len(ee)>=5:
            track.append([abs(float(e)) for e in ee[:5]])
    out_d={'episode':ep,'variant':kind,'path':str(path),'plan':d.get('b7_plan'),
        'align_step':d.get('b7_align_reached_step'), 'latch_step':d.get('gripper_latch_step'),
        'phase':d.get('b611_phase'), 'opposing_frames':sum(bool(r.get('b7_opposing_contact')) for r in rows),
        'both_frames':sum(bool(r.get('fixed_pad_contact') and r.get('moving_pad_contact')) for r in rows),
        'close_frames':len(close),'align_frames':len(align),
        'last_active_step':at.get('step'),'last_active_stage':at.get('b7_stage'),
        'last_active_joint_error_deg':at.get('tracking_error_deg'),
        'last_active_actual_deg':at.get('actual_deg'),
        'last_active_target_deg':at.get('target_deg'),
        'active_max_abs_error_deg_by_joint': [round(max(row[j] for row in track),3) for j in range(5)] if track else None,
        'snapshots':snaps}
    return out_d

reports=[]
for ep in (0,18,37,56,74):
    reports.append(inspect(ep,'BASE'))
    if ep!=56:
        for v in ('A','B'):reports.append(inspect(ep,v))
print('========== B409.12 CONTACT & JOINT ROOT CAUSE ==========',flush=True)
for r in reports:
    ep=r['episode'];v=r['variant']
    print(f'\nEP{ep:02d} {v}',flush=True)
    if r.get('error'):
        print('ERROR:',r['error'],flush=True);continue
    print('ALIGN:',r['align_step'],'LATCH:',r['latch_step'],'PHASE:',r['phase'],
          'BOTH_FRAMES:',r['both_frames'],'OPPOSING_FRAMES:',r['opposing_frames'],flush=True)
    print('LAST_ACTIVE:',r['last_active_stage'],r['last_active_step'],
          'JOINT_ERROR_DEG:',r['last_active_joint_error_deg'],flush=True)
    print('ACTIVE_MAX_ABS_JOINT_ERROR_DEG:',r['active_max_abs_error_deg_by_joint'],flush=True)
    # Representative positions: step 150 (typically ALIGN/CLOSE), 220, and last active step
    for step in (150,220,r['last_active_step']):
        s=min(r['snapshots'],key=lambda x:abs(x['step']-step)) if step in (150,220) else None
        if s is None:
            # supplemental last-active frame from report needs no extra load
            d=json.loads(Path(r['path']).read_text()); q=nearest_row(d['records'],step)
            obj=q.get('object_xyz');f=q.get('b620_fixed_pad_xyz');m=q.get('b620_moving_pad_xyz')
            s={'step':q.get('step'),'stage':q.get('b7_stage'),
               'fixed_rel_object_mm':vec(obj,f),'moving_rel_object_mm':vec(obj,m),
               'finger_center_separation_mm':distance(f,m),'jaw_gap_mm':q.get('jaw_gap_mm'),
               'fixed_hit':bool(q.get('fixed_pad_contact')),'moving_hit':bool(q.get('moving_pad_contact')),
               'contact_geoms_top':sorted([(c.get('geom'),c.get('body'),c.get('normal_force_N')) for c in q.get('contacts',[]) if isinstance(c,dict)],key=lambda t: -(float(t[2]) if isinstance(t[2],(int,float)) else 0))[:4]}
        print('STEP',s['step'],'STAGE',s['stage'],'FIXED_REL_OBJ_MM',s['fixed_rel_object_mm'],
              'MOVING_REL_OBJ_MM',s['moving_rel_object_mm'],
              'FINGER_SEP_MM',s['finger_center_separation_mm'],
              'JAW_GAP_MM',s['jaw_gap_mm'],
              'HITS',s['fixed_hit'],s['moving_hit'],flush=True)
    last=r['snapshots'][-1]
    print('FINAL_FORCE_LIMITED:',last.get('actuator_force_limited'),flush=True)

path=out/'B409_12_GEOMETRY_DIAG.json'
path.write_text(json.dumps({'stage':'B409.12','read_only':True,'results':reports,'notes':['fixed/moving pad XYZ are recorded body position proxies, not actual fingertip mesh surface and should not be interpreted as exact clearance','world XYZ offsets are not object-local coordinates; orientation must be checked before exact face classification','B409.11 trials are development-set experiments; EP56 frozen baseline remains separate']},indent=2,ensure_ascii=False))
print('\n========== B409.12 FINAL ==========',flush=True)
print('REPORTS:',len(reports),'READ_ONLY: YES','SIMULATION_RERUN: NO',flush=True)
print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
print('RESULT_JSON:',path,flush=True)
