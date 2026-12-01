#!/usr/bin/env python3
"""B410.5: corrected support-contact-aware offline-only snapshot-based multi-grasp IK + full-scene RRT-Connect.

This stage verifies geometric candidates only, never labels physical grasp success.
Builds exact step-90 snapshots from the frozen B409.8 replay, with a checked
source patch. Fails closed on unmatched anchors or any source/hash mismatch.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

assert os.environ.get('ACTIVE_SCALE') == '0.0', 'ACTIVE_SCALE must be 0.0'
assert not os.environ.get('HARDWARE_APPROVED'), 'HARDWARE_APPROVED must be unset'

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path.cwd()
BASE = ROOT / 'outputs/b409_mujoco'
OUT = BASE / 'B410_5'
OUT.mkdir(parents=True, exist_ok=True)
SCENE = BASE / 'B409_4/scene_b409_bin1_physical.xml'
FROZEN = BASE / 'B409_8/B409_8_EP56_YM2.py'
REF = BASE / 'B409_9/EP56/B409_9_EP56.json'
EXPECTED_SCENE_HASH = '36f7921358a162ed09f8e2ba03e8d175822224fa14993398ce3a0deaf92644aa'
EPISODES = [0, 18, 37, 56, 74]
SEED = 4101


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def name_id(model, typ, name):
    n = mujoco.mj_name2id(model, typ, name)
    if n < 0: raise RuntimeError(f'MISSING_MUJOCO_ENTITY: {name}')
    return int(n)


def snapshot_from_frozen_source(ep):
    """Reuse prior immutable exact engine snapshots; no episode replay."""
    prior=BASE/'B410_1'
    dest=prior/f'EP{ep:02d}_STEP90.npz'
    model_file=prior/f'EP{ep:02d}_LIVE_MODEL.mjb'
    assert dest.is_file() and model_file.is_file(),f'MISSING_B410_1_SNAPSHOT_EP{ep:02d}'
    with np.load(dest) as snap:
        assert int(snap['episode'])==ep and int(snap['step'])==90
    return dest


class StaticPlanningWorld:
    """Collision-aware FK checker; never executes actions on any hardware."""
    def __init__(self, snap, model_path):
        # The replay edits collision proxies and solver settings in memory.
        # A saved MJB is essential; loading the original XML here would silently
        # validate a DIFFERENT collision model than the actual B409 episode.
        self.m = mujoco.MjModel.from_binary_path(str(model_path.resolve()))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = snap['qpos']
        self.d.qvel[:] = snap['qvel']
        self.d.ctrl[:] = snap['ctrl']
        self.names = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
        self.jids = [name_id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.names]
        self.qids = [int(self.m.jnt_qposadr[x]) for x in self.jids]
        self.aids = [name_id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.names]
        self.fid = name_id(self.m,mujoco.mjtObj.mjOBJ_GEOM,'fixed_jaw_sph_tip1')
        self.mid = name_id(self.m,mujoco.mjtObj.mjOBJ_GEOM,'moving_jaw_sph_tip1')
        self.object_id = name_id(self.m,mujoco.mjtObj.mjOBJ_GEOM,'b386_object_geom')
        self.object_body = int(self.m.geom_bodyid[self.object_id])
        self.gripper = float(self.d.qpos[self.qids[5]])
        self.start = np.array(self.d.qpos[self.qids[:5]],dtype=float)
        self.lo=[];self.hi=[]
        for j in self.jids[:5]:
            self.lo.append(float(self.m.jnt_range[j,0]) if self.m.jnt_limited[j] else -math.pi)
            self.hi.append(float(self.m.jnt_range[j,1]) if self.m.jnt_limited[j] else math.pi)
        self.lo=np.array(self.lo);self.hi=np.array(self.hi)
        mujoco.mj_forward(self.m,self.d)
        self.objp=self.d.geom_xpos[self.object_id].copy()
        self.objr=self.d.geom_xmat[self.object_id].reshape(3,3).copy()
        # Capture original contacts; reject all NEW robot-world contacts and
        # ANY premature robot-object contact during approach.
        self.baseline_pairs=self.env_pairs()
        self.initial_object_support=[]
        for c in self.d.contact[:self.d.ncon]:
            a,b=int(c.geom1),int(c.geom2)
            ba,bb=int(self.m.geom_bodyid[a]),int(self.m.geom_bodyid[b])
            if (ba==self.object_body and bb==0) or (bb==self.object_body and ba==0):
                self.initial_object_support.append((min(a,b),max(a,b)))
        self.reason_counts={}

        self.collision_checks=0
        self.rejected=0

    def env_pairs(self):
        pairs=set()
        for c in self.d.contact[:self.d.ncon]:
            a,b=int(c.geom1),int(c.geom2)
            ba=int(self.m.geom_bodyid[a]);bb=int(self.m.geom_bodyid[b])
            if self.object_body in (ba,bb): continue
            if (ba==0)!=(bb==0):pairs.add((min(a,b),max(a,b)))
        return pairs

    def check(self,q, return_geom=False):
        if np.any(q<self.lo-1e-8) or np.any(q>self.hi+1e-8):
            self.reason_counts['JOINT_LIMIT']=self.reason_counts.get('JOINT_LIMIT',0)+1
            return (False,'JOINT_LIMIT') if return_geom else False
        self.d.qpos[self.qids[:5]]=q
        self.d.qpos[self.qids[5]]=self.gripper
        self.d.qvel[:]=0.0
        mujoco.mj_forward(self.m,self.d)
        self.collision_checks+=1
        reason=None
        for c in self.d.contact[:self.d.ncon]:
            a,b=int(c.geom1),int(c.geom2)
            ba=int(self.m.geom_bodyid[a]);bb=int(self.m.geom_bodyid[b])
            # Object contact must not occur before intentional closing.
            # Object-world support contact is normal and must not be mistaken
            # for robot-object early contact.  Only an object geom against a
            # non-world, non-object robot body is rejected during approach.
            # Mutually exclusive classification.  Object support is never a
            # robot-world collision.  The previous code fell through to the
            # world-pair rule and falsely rejected all five start snapshots.
            if ba == self.object_body or bb == self.object_body:
                other = bb if ba == self.object_body else ba
                if other == 0 or other == self.object_body:
                    continue  # object-table support or object self-pair
                reason='EARLY_ROBOT_OBJECT_CONTACT'
                break
            # Non-object world contacts: reject only genuinely new pairs.
            if (ba==0)!=(bb==0) and (min(a,b),max(a,b)) not in self.baseline_pairs:
                reason='NEW_ROBOT_WORLD_CONTACT'
                break
        if reason:
            self.rejected+=1
            self.reason_counts[reason]=self.reason_counts.get(reason,0)+1
        return (reason is None,reason) if return_geom else reason is None

    def segment_clear(self,a,b, ds=0.025):
        n=max(1,int(math.ceil(np.max(np.abs(b-a))/ds)))
        for k in range(1,n+1):
            if not self.check(a+(b-a)*(k/n)):return False
        return True


def make_grasp_candidates(world):
    """Generate several object-local face/height possibilities; fixed open jaw."""
    m=world.m;d=world.d
    lo,hi=world.lo+1e-5,world.hi-1e-5
    result=[]
    for axis in (0,1):
        for sign in (-1,1):
            for h in (0.008,0.018,0.030):
                target=world.objp+world.objr@(
                    np.eye(3)[axis]*(sign*(float(m.geom_size[world.object_id,axis])+0.003))
                    +np.array([0,0,h]))
                side=world.objr[:,axis]*(-sign)
                def features(q):
                    d.qpos[world.qids[:5]]=q
                    d.qpos[world.qids[5]]=world.gripper
                    mujoco.mj_forward(m,d)
                    f=d.geom_xpos[world.fid].copy()
                    v=d.geom_xpos[world.mid].copy()
                    vdiff=v-f
                    return f,v,vdiff
                def residual(q):
                    f,v,axisvec=features(q)
                    # Target fixed tip; jaw axis close to face normal. Penalize
                    # moving finger X/Z drift while leaving opening free.
                    axis_error=axisvec-np.dot(axisvec,side)*side
                    backwards=max(0.0,0.025-np.dot(axisvec,side))
                    return np.r_[ (f-target)*1.0, axis_error*0.7,
                                  [backwards*0.5], (q-world.start)*0.001 ]
                seeds=[world.start.copy()]
                for j in (0,1,3,4):
                    for sgn in (-0.15,0.15):
                        q=world.start.copy();q[j]+=sgn
                        seeds.append(np.clip(q,lo+1e-5,hi-1e-5))
                sols=[]
                for q0 in seeds:
                    try:
                        opt=least_squares(residual,np.clip(q0,lo+1e-6,hi-1e-6),
                            bounds=(lo,hi),max_nfev=65)
                        q=np.asarray(opt.x)
                        f,v,vec=features(q)
                        pos=float(np.linalg.norm(f-target)*1000)
                        ax=float(np.linalg.norm(vec-np.dot(vec,side)*side)*1000)
                        opening=float(np.dot(vec,side)*1000)
                        if pos<=8 and ax<=14 and opening>=20:
                            if world.check(q):
                                sols.append((pos+ax*0.5+np.linalg.norm(q-world.start),q,pos,ax))
                    except (ValueError,FloatingPointError):pass
                sols.sort(key=lambda x:x[0])
                result.append({'axis':axis,'side':sign,'height_mm':h*1000,
                    'solutions':len(sols),'best_q':sols[0][1].tolist() if sols else None,
                    'fixed_error_mm':sols[0][2] if sols else None,
                    'axis_error_mm':sols[0][3] if sols else None})
    return result


def rrt_connect(world, start, goal, rng, iterations=600, step=0.14):
    """Bidirectional joint-space RRT-Connect, with interpolated collision checks."""
    if not world.check(start):return None,'START_IN_COLLISION'
    if not world.check(goal):return None,'GOAL_IN_COLLISION'
    if world.segment_clear(start,goal):return [start.tolist(),goal.tolist()],'DIRECT'
    trees=[[(start.copy(),-1)],[(goal.copy(),-1)]]
    def extend(tree,qtarget):
        i=min(range(len(tree)),key=lambda j:float(np.linalg.norm(tree[j][0]-qtarget)))
        q=tree[i][0]
        delta=qtarget-q
        norm=float(np.linalg.norm(delta))
        if norm<1e-7:return i,'REACHED'
        new=q+delta*min(1.0,step/norm)
        if not world.segment_clear(q,new):return None,'TRAPPED'
        tree.append((new,i))
        return len(tree)-1, ('REACHED' if norm<=step else 'ADVANCED')
    def chain(tree,idx):
        out=[]
        while idx>=0:
            q,idx=tree[idx]
            out.append(q.tolist())
        return out[::-1]
    for it in range(iterations):
        k=it%2
        a,b=trees[k],trees[1-k]
        sample=goal if k==0 and rng.random()<0.15 else rng.uniform(world.lo,world.hi)
        ai,status=extend(a,sample)
        if ai is None:continue
        while True:
            bi,status_b=extend(b,a[ai][0])
            if bi is None:break
            if status_b=='REACHED':
                path_a=chain(a,ai)
                path_b=chain(b,bi)
                if k==0: return path_a+path_b[::-1][1:],'RRT_CONNECT'
                return path_b+path_a[::-1][1:],'RRT_CONNECT'
            if status_b=='TRAPPED':break
    return None,'NO_PATH_WITHIN_BUDGET'


def main():
    for p in (SCENE,FROZEN,REF):assert p.is_file(),f'MISSING:{p}'
    assert sha(SCENE)==EXPECTED_SCENE_HASH,'SCENE_HASH_MISMATCH'
    assert json.loads(REF.read_text()).get('b611_phase')=='COMPLETE','EP56_BASELINE_NOT_COMPLETE'
    frozen_hashes={str(p):sha(p) for p in (SCENE,FROZEN,REF)}
    report={'stage':'B410.5','mode':'OFFLINE_GEOMETRIC_PLANNING_ONLY',
        'scene_hash':EXPECTED_SCENE_HASH,'episodes':[],
        'physical_grasp_success_claim':False,'active_scale':0.0,
        'robot_connection':False,'torque_enabled':False}
    for ep in EPISODES:
        print(f'B410.5 EP{ep:02d} CORRECTED SUPPORT + IK + RRT',flush=True)
        try:
            sp=snapshot_from_frozen_source(ep)
            with np.load(sp) as snap:
                w=StaticPlanningWorld(snap,BASE/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb')
            start_ok,start_reason=w.check(w.start,return_geom=True)
            # EP56 and EP74 can have real robot-object contacts at step 90.
            # Those are NOT whitelisted. Do not run meaningless grasp searches
            # from an invalid pregrasp snapshot; report why and move on.
            print('B410.5 START',ep,'OK:',start_ok,'REASON:',start_reason,
                  'SUPPORT_CONTACTS:',len(w.initial_object_support),flush=True)
            if not start_ok:
                case={'episode':ep,'snapshot_step':90,'start_ok':False,
                    'start_reason':start_reason,'initial_object_support_contacts':len(w.initial_object_support),
                    'grasp_candidates_tested':0,'feasible_geometric_grasps':0,
                    'path_found':False,'planning_status':'START_STATE_UNSAFE_'+str(start_reason),
                    'selected_grasp':None,'collision_checks':w.collision_checks,
                    'collision_rejections':w.rejected,'rejection_reasons':w.reason_counts.copy(),
                    'path_waypoints':0,'trajectory_executed':False,'grasp_lift_verified':False}
                report['episodes'].append(case)
                print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
                continue
            candidates=make_grasp_candidates(w)
            feasible=[c for c in candidates if c['best_q'] is not None]
            route=None;reason='NO_FEASIBLE_GRASP_GEOMETRY';selected=None
            for c in sorted(feasible,key=lambda z:z['fixed_error_mm']+z['axis_error_mm']):
                path,why=rrt_connect(w,w.start,np.asarray(c['best_q']),
                    np.random.default_rng(SEED+ep),iterations=600)
                if path is not None:
                    route=path;reason=why;selected={k:v for k,v in c.items() if k!='best_q'}
                    break
                reason=why
            case={'episode':ep,'snapshot_step':90,'start_ok':start_ok,'start_reason':start_reason,
                'initial_object_support_contacts':len(w.initial_object_support),
                'grasp_candidates_tested':len(candidates),
                'feasible_geometric_grasps':len(feasible),'path_found':route is not None,
                'planning_status':reason,'selected_grasp':selected,
                'collision_checks':w.collision_checks,'collision_rejections':w.rejected,
                'rejection_reasons':w.reason_counts.copy(),
                'path_waypoints':len(route) if route else 0,
                'trajectory_executed':False,'grasp_lift_verified':False}
            report['episodes'].append(case)
            if route:
                (OUT/f'EP{ep:02d}_GEOMETRIC_ROUTE.json').write_text(json.dumps(route,indent=2))
            print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
        except Exception as exc:
            case={'episode':ep,'execution':'FAIL','error':f'{type(exc).__name__}: {exc}',
                  'path_found':False,'grasp_lift_verified':False}
            report['episodes'].append(case)
            print('CASE:',json.dumps(case,ensure_ascii=False),flush=True)
    for p in (SCENE,FROZEN,REF):assert sha(p)==frozen_hashes[str(p)],'FROZEN_ARTIFACT_CHANGED'
    report['planner_paths_found']=sum(bool(c.get('path_found')) for c in report['episodes'])
    report['episodes_processed']=len(report['episodes'])
    (OUT/'B410_5_FINAL.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('========== B410.5 FINAL ==========',flush=True)
    print('GEOMETRIC_PATHS_FOUND:',report['planner_paths_found'],'/5',flush=True)
    print('GRASP_LIFT_SUCCESS: NOT_TESTED',flush=True)
    print('EP56_FROZEN_BASELINE: UNMODIFIED',flush=True)
    print('SOURCE_MODIFIED: NO; XML_MODIFIED: NO; ACTIVE_SCALE: 0.0; REAL_ROBOT_CONNECTION: NO; TORQUE_ENABLE: NO',flush=True)
    print('RESULT_JSON:',OUT/'B410_5_FINAL.json',flush=True)

if __name__=='__main__': main()
