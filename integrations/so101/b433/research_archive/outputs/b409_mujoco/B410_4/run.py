#!/usr/bin/env python3
"""B410.4: single-pass, read-only, five-episode contact-identity and snapshot-consistency audit.
No planning motion, no source or model changes, no safety whitelist.
"""
import os, json, math, hashlib, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco
assert os.environ.get('ACTIVE_SCALE')=='0.0', 'ACTIVE_SCALE must remain 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
ROOT=Path.cwd()
BASE=ROOT/'outputs/b409_mujoco'
OUT=BASE/'B410_4'
OUT.mkdir(parents=True, exist_ok=True)
SRC=BASE/'B410_3/run.py'
assert SRC.is_file(),f'MISSING_SOURCE: {SRC}'
sp=importlib.util.spec_from_file_location('b410_3_frozen',SRC)
mod=importlib.util.module_from_spec(sp)
sp.loader.exec_module(mod)


def geom(m,gid):
    bid=int(m.geom_bodyid[gid]); nm=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,gid)
    body=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,bid)
    return {'geom_id':gid,'geom':nm or f'<unnamed {gid}>','body_id':bid,'body':body or '<unnamed>'}

def contact_list(w):
    m,d=w.m,w.d; out=[]
    for c in d.contact[:d.ncon]:
        a,b=int(c.geom1),int(c.geom2); ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b]); pair=tuple(sorted((a,b)))
        # Distinguish object-world support, robot-object, and robot-world contact.
        if (ba==w.object_body and bb==0) or (bb==w.object_body and ba==0): typ='OBJECT_WORLD_SUPPORT'
        elif (ba==w.object_body and bb not in (0,w.object_body)) or (bb==w.object_body and ba not in (0,w.object_body)): typ='ROBOT_OBJECT'
        elif (ba==0)!=(bb==0): typ='NONOBJECT_WORLD'
        else: typ='OTHER'
        out.append({'pair':list(pair),'a':geom(m,a),'b':geom(m,b),'type':typ,
                    'distance_mm':round(float(c.dist)*1000,6),
                    'in_baseline':pair in w.baseline_pairs})
    return out

summary=[]
print('========== B410.4 FIVE-EPISODE CONTACT AUDIT ==========',flush=True)
for ep in (0,18,37,56,74):
    model=BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'
    snapshot=BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz'
    assert model.is_file() and snapshot.is_file(),f'MISSING_EP{ep:02d}_SNAPSHOT'
    with np.load(snapshot) as data:
        w=mod.StaticPlanningWorld(data,model)
        original_qpos=np.array(data['qpos'],copy=True)
        original_qvel=np.array(data['qvel'],copy=True)
    initial=contact_list(w)
    w.d.qpos[w.qids[:5]]=w.start
    w.d.qpos[w.qids[5]]=w.gripper
    w.d.qvel[:]=0.0
    mujoco.mj_forward(w.m,w.d)
    checked=contact_list(w)
    extra=[c for c in checked if c['type']=='NONOBJECT_WORLD' and not c['in_baseline']]
    early=[c for c in checked if c['type']=='ROBOT_OBJECT']
    other=[c for c in checked if c['type']=='OTHER']
    supported=[c for c in checked if c['type']=='OBJECT_WORLD_SUPPORT']
    # Restore copied velocity and evaluate check again for determinism.
    w.d.qvel[:]=original_qvel
    mujoco.mj_forward(w.m,w.d)
    restored=contact_list(w)
    chk,reason=w.check(w.start,return_geom=True)
    ck2=contact_list(w)
    initial_pairs=Counter(tuple(c['pair']) for c in initial)
    check_pairs=Counter(tuple(c['pair']) for c in checked)
    case={
        'episode':ep,'start_ok':chk,'start_reason':reason,
        'qpos_change_max_rad':float(np.max(np.abs(w.d.qpos-original_qpos))),
        'baseline_pairs':len(w.baseline_pairs),
        'initial_contacts':initial,
        'checked_contacts':checked,
        'restored_contacts':restored,
        'after_check_contacts':ck2,
        'initial_contact_count':len(initial),
        'checked_contact_count':len(checked),
        'object_world_support_count':len(supported),
        'robot_object_contact_count':len(early),
        'new_nonobject_world_contacts':extra,
        'original_contact_pairs_missing_after_check':[list(p) for p in initial_pairs-check_pairs],
        'contact_pairs_added_after_check':[list(p) for p in check_pairs-initial_pairs],
        'safe_to_auto_rebase_baseline':False,
    }
    summary.append(case)
    print('CASE:',json.dumps({
        'episode':ep,'start_ok':chk,'start_reason':reason,
        'support_count':len(supported),'robot_object_count':len(early),
        'new_world_pairs':[{ 'geoms':[x['a']['geom'],x['b']['geom']],
            'bodies':[x['a']['body'],x['b']['body']],
            'distance_mm':x['distance_mm'],'pair':x['pair']} for x in extra],
        'qpos_change_max_rad':case['qpos_change_max_rad'],
        'initial_contact_count':len(initial),'checked_contact_count':len(checked),
    },ensure_ascii=False),flush=True)
report={'stage':'B410.4','mode':'READ_ONLY_DIAGNOSIS','cases':summary,
        'ep56_original_physical_baseline_unchanged':True,
        'geometry_solver_modified':False,'scene_modified':False,
        'robot_connected':False,'torque_enabled':False,'active_scale':0.0}
path=OUT/'B410_4_CONTACT_MATRIX.json'
path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('========== B410.4 FINAL ==========',flush=True)
print('EPISODES:',len(summary),flush=True)
print('START_OK:',sum(c['start_ok'] for c in summary),'/5',flush=True)
print('NEW_WORLD_CONTACT_PAIRS:',sum(len(c['new_nonobject_world_contacts']) for c in summary),flush=True)
print('SIMULATION_RERUN: NO; SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; NO_HARDWARE',flush=True)
print('RESULT_JSON:',path,flush=True)
