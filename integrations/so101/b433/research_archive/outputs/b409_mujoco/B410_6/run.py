#!/usr/bin/env python3
"""B410.6 offline-only joint geometric rejection attribution on five frozen snapshots.
No changes to scenes, source, actuators, or legacy reports. No simulated motion.
"""
import os
assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE MUST BE 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'
import hashlib, importlib.util, json, math, collections
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT=Path.cwd(); BASE=ROOT/'outputs/b409_mujoco'; OUT=BASE/'B410_6'; OUT.mkdir(parents=True,exist_ok=True)
SOURCE=BASE/'B410_5/run.py'; SCENE=BASE/'B409_4/scene_b409_bin1_physical.xml'
assert SOURCE.is_file() and SCENE.is_file()
sp=importlib.util.spec_from_file_location('b410_5_read_only',SOURCE)
module=importlib.util.module_from_spec(sp);sp.loader.exec_module(module)
REF=BASE/'B409_9/EP56/B409_9_EP56.json'
assert REF.is_file() and json.loads(REF.read_text()).get('b611_phase')=='COMPLETE'
FREEZE=[SOURCE,SCENE,REF]
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in FREEZE}

# Record only *genuinely* disallowed robot--world and robot--object pairs;
# object--world support and baseline robot--world pairs are not part of this report.
def geom_name(m,gid):
    return mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(gid)) or f'geom_{gid}'
def colliding_pairs(world):
    mm=world.m; dd=world.d
    hits=[]
    for c in dd.contact[:dd.ncon]:
        a,b=int(c.geom1),int(c.geom2)
        ba,bb=int(mm.geom_bodyid[a]),int(mm.geom_bodyid[b])
        if world.object_body in (ba,bb):
            other=bb if ba==world.object_body else ba
            if other in (0,world.object_body): continue
            typ='ROBOT_OBJECT_CONTACT'
        elif (ba==0)!=(bb==0):
            if (min(a,b),max(a,b)) in world.baseline_pairs:continue
            typ='NEW_ROBOT_WORLD_CONTACT'
        else:continue
        hits.append({'type':typ,'geoms':[geom_name(mm,a),geom_name(mm,b)],
                     'geom_ids':[a,b],'bodies':[ba,bb],
                     'distance_mm':round(float(c.dist)*1000,5)})
    return hits

def inspect_ep(ep):
    p=BASE/'B410_1'/f'EP{ep:02d}_STEP90.npz'; mb=BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'
    assert p.is_file() and mb.is_file()
    with np.load(p) as snap:world=module.StaticPlanningWorld(snap,mb)
    start_ok,start_reason=world.check(world.start,True)
    start_pairs=colliding_pairs(world)
    # Run SAME bounded IK objectives/seeds as B410.5, but preserve near-miss candidates
    # rather than discarding them just because the final pose was in contact.
    m,d=world.m,world.d; lo,hi=world.lo+1e-5,world.hi-1e-5
    samples=[]; counts=collections.Counter(); examples={}
    for axis in (0,1):
      for sign in (-1,1):
       for height in (0.008,0.018,0.030):
        target=world.objp+world.objr@(np.eye(3)[axis]*(sign*(float(m.geom_size[world.object_id,axis])+0.003))+np.array([0,0,height]))
        side=world.objr[:,axis]*(-sign)
        def features(q):
            d.qpos[world.qids[:5]]=q; d.qpos[world.qids[5]]=world.gripper
            mujoco.mj_forward(m,d)
            f=d.geom_xpos[world.fid].copy(); v=d.geom_xpos[world.mid].copy()
            return f,v,v-f
        def residual(q):
            f,v,axisvec=features(q)
            axis_error=axisvec-np.dot(axisvec,side)*side
            backwards=max(0.,0.025-np.dot(axisvec,side))
            return np.r_[(f-target),axis_error*0.7,[backwards*0.5],(q-world.start)*0.001]
        seeds=[world.start.copy()]
        for j in (0,1,3,4):
            for delta in (-0.15,0.15):
                q=world.start.copy();q[j]+=delta
                seeds.append(np.clip(q,lo+1e-5,hi-1e-5))
        best=None; eligible=0; collision_free=0
        for q0 in seeds:
            try:
                opt=least_squares(residual,np.clip(q0,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=65)
            except (ValueError,FloatingPointError): continue
            q=np.asarray(opt.x); f,v,vec=features(q)
            pos=float(np.linalg.norm(f-target)*1000)
            ax=float(np.linalg.norm(vec-np.dot(vec,side)*side)*1000)
            opening=float(np.dot(vec,side)*1000)
            good_geom=pos<=8 and ax<=14 and opening>=20
            if not good_geom:continue
            eligible+=1
            clear,reason=world.check(q,True)
            hits=colliding_pairs(world)
            if clear:collision_free+=1
            else:
                for hit in hits:
                    key=f"{hit['type']}:{' <-> '.join(hit['geoms'])}"
                    counts[key]+=1; examples.setdefault(key,hit)
            entry={'axis':axis,'side':sign,'height_mm':round(height*1000,1),
                   'position_error_mm':round(pos,4),'axis_error_mm':round(ax,4),
                   'opening_mm':round(opening,4),'clear':clear,'reason':reason,
                   'hits':hits[:5], 'q_rad':[round(float(x),5) for x in q]}
            score=pos+0.5*ax+float(np.linalg.norm(q-world.start))
            if best is None or score<best[0]:best=(score,entry)
        samples.append({'axis':axis,'side':sign,'height_mm':round(height*1000,1),
                        'geometrically_eligible':eligible,'collision_free':collision_free,
                        'best_geometric_candidate':best[1] if best else None})
    # Revalidate start after IK modified world state
    world.check(world.start)
    summary={'episode':ep,'start_ok':start_ok,'start_reason':start_reason,
             'start_contacts':start_pairs,'geometric_candidates':sum(x['geometrically_eligible'] for x in samples),
             'collision_free_candidates':sum(x['collision_free'] for x in samples),
             'blocking_pairs_ranked':[{'name':k,'count':v,'example':examples[k]} for k,v in counts.most_common(15)],
             'candidate_groups':samples,'trajectory_executed':False,'grasp_success_claim':False}
    return summary

result={'stage':'B410.6','purpose':'BATCH_ROOT_CAUSE_NO_PLANNER_PATCH',
        'active_scale':0.0,'episodes':[],'source_unchanged':True,'xml_unchanged':True,
        'real_robot_connection':False,'torque_enabled':False}
for ep in (0,18,37,56,74):
    case=inspect_ep(ep); result['episodes'].append(case)
    print('CASE:',json.dumps({k:case[k] for k in ('episode','start_ok','start_reason','start_contacts','geometric_candidates','collision_free_candidates','blocking_pairs_ranked')},ensure_ascii=False),flush=True)
for p in FREEZE:assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)],f'FROZEN_ARTIFACT_MODIFIED {p}'
out=OUT/'B410_6_FINAL.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('========== B410.6 FINAL ==========',flush=True)
print('EPISODES:',len(result['episodes']),'NO_DYNAMICS; ORIGINAL_SOURCE_UNCHANGED; XML_UNCHANGED; ACTIVE_SCALE=0.0; NO_HARDWARE',flush=True)
print('RESULT_JSON:',out,flush=True)
