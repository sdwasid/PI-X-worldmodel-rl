#!/usr/bin/env python3
"""B425.03.5: paired real-to-sim static observation audit, no physics stepping."""
import os,sys,json,hashlib,zipfile,time,traceback,subprocess,shutil,io
from pathlib import Path
H=Path.home(); R=H/'Projects/SO101-ACT-Residual-PPO'; B=R/'outputs/b409_mujoco'
CK=R/'outputs/b398_vla/b398_3_finetune/B398_3_6_SMOLVLA_1000/checkpoints/001000/pretrained_model'
DATA=H/'.cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75'
MAPPING={'stage': 'B407.43.3.5.15', 'status': 'PASS', 'method': 'bidirectional_affine_joint_mapping', 'joint_order': ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'], 'offsets_deg': {'shoulder_pan': 0.0, 'shoulder_lift': 23.912088394165036, 'elbow_flex': 0.0, 'wrist_flex': -0.7637324763067568, 'wrist_roll': 0.0, 'gripper': 0.0}, 'angular_mapping': {'act_to_mujoco': 'deg2rad(act + offset)', 'mujoco_to_act': 'rad2deg(qpos) - offset'}, 'gripper_mapping': {'act_to_mujoco': 'normalized_0_100_to_joint_range', 'mujoco_to_act': 'joint_range_to_normalized_0_100'}, 'state_roundtrip_max_error': 1.4210854715202004e-14, 'action_roundtrip_max_error': 1.4210854715202004e-14, 'ep00_initial_error': 3.552713678800501e-15, 'frames': 26923, 'episodes': 75, 'physics_step': False, 'hardware_connected': False, 'torque_enable': False, 'active_scale': 0.0}
CONTRACT={'model': __import__('os').environ['SO101_MUJOCO_MODEL'], 'model_sha256': 'fd1089cef4ac9a4f947e8e792a181e510a98392fc61b068974f1f4c0fb49b223', 'initial_archive': __import__('os').environ['SO101_INITIAL_ARCHIVE'], 'joints': [{'id': 0, 'name': 'shoulder_pan', 'type': 3, 'qposadr': 0, 'dofadr': 0, 'limited': True, 'range': [-1.91986, 1.91986]}, {'id': 1, 'name': 'shoulder_lift', 'type': 3, 'qposadr': 1, 'dofadr': 1, 'limited': True, 'range': [-1.7453293, 1.7453293]}, {'id': 2, 'name': 'elbow_flex', 'type': 3, 'qposadr': 2, 'dofadr': 2, 'limited': True, 'range': [-1.69, 1.69]}, {'id': 3, 'name': 'wrist_flex', 'type': 3, 'qposadr': 3, 'dofadr': 3, 'limited': True, 'range': [-1.728451343, 1.728451343]}, {'id': 4, 'name': 'wrist_roll', 'type': 3, 'qposadr': 4, 'dofadr': 4, 'limited': True, 'range': [-2.7438473, 2.7438473]}, {'id': 5, 'name': 'gripper', 'type': 3, 'qposadr': 5, 'dofadr': 5, 'limited': True, 'range': [-0.174533, 1.7453292]}, {'id': 6, 'name': 'b386_object_freejoint', 'type': 0, 'qposadr': 6, 'dofadr': 6, 'limited': False, 'range': [0.0, 0.0]}], 'actuators': [{'id': 0, 'name': 'shoulder_pan', 'trntype': 0, 'trnid': [0, -1], 'gear': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ctrlrange': [-1.91986, 1.91986], 'ctrllimited': True, 'biastype': 1, 'gainprm': [998.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'biasprm': [0.0, -998.22, -2.731, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {'id': 1, 'name': 'shoulder_lift', 'trntype': 0, 'trnid': [1, -1], 'gear': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ctrlrange': [-1.74533, 1.74533], 'ctrllimited': True, 'biastype': 1, 'gainprm': [998.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'biasprm': [0.0, -998.22, -2.731, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {'id': 2, 'name': 'elbow_flex', 'trntype': 0, 'trnid': [2, -1], 'gear': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ctrlrange': [-1.69, 1.69], 'ctrllimited': True, 'biastype': 1, 'gainprm': [998.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'biasprm': [0.0, -998.22, -2.731, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {'id': 3, 'name': 'wrist_flex', 'trntype': 0, 'trnid': [3, -1], 'gear': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ctrlrange': [-1.728451343, 1.728451343], 'ctrllimited': True, 'biastype': 1, 'gainprm': [998.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'biasprm': [0.0, -998.22, -2.731, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {'id': 4, 'name': 'wrist_roll', 'trntype': 0, 'trnid': [4, -1], 'gear': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ctrlrange': [-2.74385, 2.84121], 'ctrllimited': True, 'biastype': 1, 'gainprm': [998.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'biasprm': [0.0, -998.22, -2.731, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {'id': 5, 'name': 'gripper', 'trntype': 0, 'trnid': [5, -1], 'gear': [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ctrlrange': [-0.17453, 1.74533], 'ctrllimited': True, 'biastype': 1, 'gainprm': [998.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'biasprm': [0.0, -998.22, -2.731, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}], 'cameras': ['front_cam', 'wrist_cam'], 'qpos': [-0.6404045773914557, 0.5489751765385501, -1.1480855001565768, 1.7284084226374665, -2.276456624160752, 0.2799949137217581, 0.2724374262872851, 0.1648256710564909, 0.1117562203864719, 0.9957141828181312, 0.05298832523792318, -0.07548589182155833, -0.006883578953227182], 'ctrl': [-0.6403995592277851, 0.5481638460097884, -1.1485736570725809, 1.7283276592859687, -2.27645995203017, 0.2798309774269148], 'timestep': 0.0025, 'time': 50.08749999999069, 'expected_object_xyz': [0.2724374262872851, 0.1648256710564909, 0.1117562203864719]}
CONTROLLER_SOURCE='"""Simulation-only paired symbolic language routing with a shared grasp prefix.\nNo new grasp synthesis or learned language routing.\n"""\nimport os, ast, json, hashlib, types, time, traceback, zipfile\nfrom pathlib import Path\nimport numpy as np\nimport mujoco\nfrom scipy.optimize import least_squares, lsq_linear\nassert os.environ.get(\'ACTIVE_SCALE\') == \'0.0\'\nassert not any(k in os.environ for k in (\'SO101_HARDWARE_CONNECT_APPROVED\',\'SO101_HARDWARE_SETUP_APPROVED\',\'SO101_HARDWARE_TORQUE_APPROVED\',\'SO101_HARDWARE_APPROVED\',\'HARDWARE_APPROVED\'))\nB=Path.cwd()/\'outputs/b409_mujoco\'; OUT=Path(B422_OUTPUT); OUT.mkdir(exist_ok=True)\nMAX_SECONDS=300.; MAX_PROBES=45000; MAX_COMMITS=1500\nRELEASE_STEPS=1600; RELEASE_PROBES=12000\nsha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()\nprotected={}\nfor rel,h in {\n\'B421_04_10/run.py\':\'3691a5de2b0bd313d637cf624d3ef20c4ddb588846b5b1b1a7202a5f13442fcf\',\n\'B421_04_7/run.py\':\'66c076e1dbeef988f268641efdbd33fb716e5b8d6d5c783462b9f850472de4d6\',\n\'B421_04_7/B421_04_7_FINAL.json\':\'2a006ac68601db8783d0c75b11cc932063e9e8d9de979fff990db1958a852b5c\',\n\'B421_04_7/EP18_right_CONTAINED_LOWER_placement_trace.json\':\'12c047d6638a419075376508e8959a9ee4bd94191eeeeb762707b505ccf0ed5b\'}.items():\n    p=B/rel; assert sha(p)==h,rel; protected[p]=h\n# Import the same definitions as the preceding placement experiment.\np=B/\'B411_02/run.py\'; text=p.read_text(); anchor="\\nsummary={\'stage\':\'B411.02\'"; assert text.count(anchor)==1\nold=types.ModuleType(\'b421_grasp_defs\'); exec(compile(text.split(anchor)[0],str(p),\'exec\'),old.__dict__)\nprotected.update(old.protected)\nfor snap,trace in old.CFG.values():\n    for rel in (snap,trace): protected[B/rel]=sha(B/rel)\n\nfor rel,h in {\'B421_05_2/run.py\':\'bdeaf81b69d08e485fdcdb653d923b7cbd60e4e35eb500d25c63191630ed6dab\', \'B421_05_2/B421_05_2_FINAL.json\':\'a70a766955dace474c4f8bc9fd45143181f5e998dfb77a78921c7d61343c65a1\'}.items():\n    p=B/rel; assert sha(p)==h,rel; protected[p]=h\n\ndef place(c,direction,route,deadline,mode="screen", supplied_plan=None, visual_id=None, visual_center=None):\n    m,d,w=c.m,c.d,c.w; fk=mujoco.MjData(m); trial=c.trial; clone=old.prev.v.clone_state\n    def gid(name):\n        i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name); assert i>=0,name; return i\n    bins=[gid(\'b409_bin1_physical_floor\'),gid(\'b386_visual_bin2_floor\')]\n    cam=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,\'front_cam\'); assert cam>=0\n    # Camera-right axis; explicit symbolic router, not a learned goal selector.\n    right=d.cam_xmat[cam].reshape(3,3)[:,0]\n    assert visual_id in (1,2)\n    goal_id=bins[visual_id-1]\n    actual_center=d.geom_xpos[goal_id].copy()\n    center=np.asarray(visual_center,dtype=float).copy()\n    assert center.shape==(3,) and np.isfinite(center).all()\n    # Known nominal scene geometry is retained for physical safety checks.\n    # Planning uses the visually estimated horizontal center.\n    center[2]=actual_center[2]\n    bin_index=1 if goal_id==gid(\'b409_bin1_physical_floor\') else 2\n    walls=[gid(f\'b386_visual_bin{bin_index}_{x}\') for x in (\'left\',\'right\',\'near\',\'far\')]\n    all_walls=[gid(f\'b386_visual_bin{k}_{x}\') for k in (1,2) for x in (\'left\',\'right\',\'near\',\'far\')]\n    def extent(data,i): return np.abs(data.geom_xmat[i].reshape(3,3))@m.geom_size[i,:3]\n    wall_top=max(float(d.geom_xpos[i,2]+extent(d,i)[2]) for i in all_walls)\n\n    CLEARANCE_MARGIN = .008\n    CLEARANCE_TARGET = .012\n\n    def bottom(data):\n        return float(\n            data.geom_xpos[c.obj,2]\n            - extent(data,c.obj)[2]\n        )\n\n    def top_clear(data):\n        return (\n            bottom(data)\n            >= wall_top + CLEARANCE_MARGIN\n        )\n\n    support_ids={i for i in range(m.ngeom) if int(m.geom_bodyid[i])==0 and (w.name(i) or \'\').startswith((\'b409_table_\',\'b409_bin1_physical_floor\'))}\n    support_ids.add(goal_id)\n    def supports(data):\n        return [int(x.geom2) if int(x.geom1)==c.obj else int(x.geom1) for x in data.contact[:data.ncon] if c.obj in (int(x.geom1),int(x.geom2)) and int(m.geom_bodyid[int(x.geom2) if int(x.geom1)==c.obj else int(x.geom1)])==0]\n    # Explicit regional mapping: only the observed coplanar right table is eligible.\n    target_support_ids={goal_id}\n    if visual_id==2:\n        table=gid(\'b409_table_far\')\n        assert int(m.geom_bodyid[table])==0\n        assert m.geom_type[table]==mujoco.mjtGeom.mjGEOM_BOX\n        assert m.geom_type[goal_id]==mujoco.mjtGeom.mjGEOM_BOX\n        assert abs((d.geom_xpos[table,2]+extent(d,table)[2])-(center[2]+extent(d,goal_id)[2]))<=1e-6\n        target_support_ids.add(table)\n\n    def target_contact(data,x):\n        ids={int(x.geom1),int(x.geom2)}\n        if c.obj not in ids or len(ids)!=2: return False\n        i=next(iter(ids-{c.obj}))\n        if i not in target_support_ids or not inside(data): return False\n        p=np.asarray(x.pos)\n        top=float(center[2]+extent(data,goal_id)[2])\n        if abs(p[2]-top)>.002 or bottom(data)<top-.003: return False\n        if abs(float(x.frame[2]))<.9: return False\n        if np.any(np.abs(p[:2]-actual_center[:2])>m.geom_size[goal_id,:2]-.004): return False\n        if np.any(np.abs(p[:2]-data.geom_xpos[i,:2])>extent(data,i)[:2]+1e-6): return False\n        return True\n\n    def loaded_support(data):\n        force=0.\n        for i in range(data.ncon):\n            x=data.contact[i]\n            if target_contact(data,x):\n                cf=np.zeros(6); mujoco.mj_contactForce(m,data,i,cf)\n                force+=max(0.,float(cf[0]))\n        return force\n\n    def target_supported(data):\n        return inside(data) and loaded_support(data)>0.\n\n    def inside(data):\n        # Conservative footprint containment within the designated floor footprint.\n        return bool(np.all(np.abs(data.geom_xpos[c.obj,:2]-actual_center[:2])+extent(data,c.obj)[:2] <= m.geom_size[goal_id,:2]-.004) and np.all(np.abs(data.geom_xpos[c.obj,:2]-center[:2])+extent(data,c.obj)[:2] <= m.geom_size[goal_id,:2]-.004))\n    pos=d.geom_xpos[w.fid].copy(); rot=d.geom_xmat[w.fid].copy(); obj=d.geom_xpos[c.obj].copy(); jaw=float(d.ctrl[c.a[5]])\n    def gap(q):\n        fk.qpos[:]=d.qpos; fk.qpos[c.q[5]]=q; mujoco.mj_forward(m,fk); return np.linalg.norm(fk.geom_xpos[w.fid]-fk.geom_xpos[w.mid])\n    sign=-1 if gap(max(c.lo[5],jaw-.005))<gap(min(c.hi[5],jaw+.005)) else 1\n    from collections import Counter\n    rejects=Counter()\n    ref_local=c.ref_rotation.reshape(3,3).T@c.ref\n    def slips(data):\n        relative=data.geom_xpos[c.obj]-data.geom_xpos[w.fid]\n        return (float(np.linalg.norm(data.geom_xmat[w.fid].reshape(3,3).T@relative-ref_local)*1000),float(np.linalg.norm(relative-c.ref)*1000))\n    trace=[]; probes=0; row=dict(route=route,events=[],bin_index=bin_index,target_xy=center[:2].tolist(),camera_right_axis=right.tolist(),placement_pass=False,phase=\'TRANSFER\',max_slip_mm=0.)\n    release_start=None\n    release_probe_start=None\n    def budget():\n        if time.monotonic() >= deadline: raise RuntimeError(\'PLACEMENT_TIME_BUDGET_EXHAUSTED\')\n        if release_start is None:\n            if probes >= MAX_PROBES or len(trace) >= MAX_COMMITS: raise RuntimeError(\'PLACEMENT_BUDGET_EXHAUSTED\')\n        elif len(trace)-release_start >= RELEASE_STEPS or probes-release_probe_start >= RELEASE_PROBES:\n            raise RuntimeError(\'RELEASE_PHASE_BUDGET_EXHAUSTED\')\n    def transition(phase):\n        row[\'phase\']=phase; row[\'events\'].append(dict(phase=phase,steps=len(trace),probes=probes))\n        print(\'PHASE\',direction,route,phase,flush=True)\n    def record_wrong_support(data, ids):\n        report=row.setdefault(\'wrong_support_detail\',{})\n        for i in set(ids):\n            if i==goal_id: continue\n            key=str(i)+\':\'+str(w.name(i))\n            item=report.setdefault(key,dict(count=0, geom_id=i,\n                name=w.name(i), center=data.geom_xpos[i].tolist(),\n                size=m.geom_size[i].tolist(),\n                top_m=float(data.geom_xpos[i,2]+extent(data,i)[2]),\n                target_name=w.name(goal_id),\n                target_top_m=float(center[2]+extent(data,goal_id)[2]),\n                contacts=[]))\n            item[\'count\']+=1\n            if len(item[\'contacts\'])<5:\n                for k in range(data.ncon):\n                    contact=data.contact[k]\n                    if {int(contact.geom1),int(contact.geom2)}=={int(c.obj),i}:\n                        cf=np.zeros(6); mujoco.mj_contactForce(m,data,k,cf)\n                        item[\'contacts\'].append(dict(position=contact.pos.tolist(),\n                            distance_m=float(contact.dist), normal_force_N=float(cf[0]),\n                            object_bottom_m=bottom(data), inside=inside(data)))\n    def valid(data,phase):\n        nonlocal probes\n        budget(); probes+=1\n        f,opp,support,bad=c.metrics(data); slip,world_slip=slips(data)\n        def reject(reason):\n            rejects[reason]+=1\n            return False,f,slip\n        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.isfinite(data.ctrl).all() and np.isfinite(f).all() and np.isfinite(slip) and np.isfinite(world_slip)):\n            return reject(\'NONFINITE_SIM_STATE\')\n        if bad: return reject(\'FORBIDDEN_CONTACT:\'+str(bad[0]))\n        if max(f)>12: return reject(\'FORCE_LIMIT\')\n        if w.clearance(data)[0]<=0: return reject(\'CLEARANCE\')\n        relative=rot.reshape(3,3).T@data.geom_xmat[w.fid].reshape(3,3)\n        angle=float(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))\n        if phase in (\'CLEAR_WALLS\',\'TRANSFER\',\'LOWER\') and angle>np.deg2rad(20): return reject(\'ORIENTATION\')\n        ids=supports(data)\n        if any(i not in support_ids for i in ids):\n            record_wrong_support(data,ids)\n            return reject(\'WRONG_SUPPORT\')\n        if phase in (\'TRANSFER\',\'CLEAR_WALLS\') and ids:\n            return reject(\'TRANSFER_SUPPORT\')\n\n        if phase==\'TRANSFER\' and not top_clear(data):\n            return reject(\'OBJECT_WALL_CLEARANCE\')\n\n        if phase in (\'LOWER\',\'RELEASE\') and not inside(data):\n            return reject(\'OBJECT_OUTSIDE_TARGET\')\n\n\n        if phase in (\'LOWER\',\'RELEASE\'):\n            for x in data.contact[:data.ncon]:\n                pair=(int(x.geom1),int(x.geom2))\n                if c.obj in pair:\n                    other=pair[1] if pair[0]==c.obj else pair[0]\n                    if other in ids and not target_contact(data,x):\n                        record_wrong_support(data,ids)\n                        return reject(\'WRONG_TARGET_SUPPORT\')\n        if phase in (\'CLEAR_WALLS\',\'TRANSFER\',\'LOWER\'):\n            if min(f)<.8: return reject(\'LOW_FORCE\')\n            if not opp: return reject(\'NORMALS\')\n            if slip>5: return reject(\'LOCAL_SLIP\')\n        return True,f,slip\n\n    def inspect(data,phase):\n        nonlocal probes\n        probes=0\n        p=\'RELEASE\' if phase==\'RELEASE_RETREAT\' else phase\n        assert p in (\'CLEAR_WALLS\',\'TRANSFER\',\'LOWER\',\'RELEASE\'),phase\n        ok,f,slip=valid(data,p)\n        speed=float(np.linalg.norm(data.cvel[w.object_body][3:]))\n        angular=float(np.linalg.norm(data.cvel[w.object_body][:3]))\n        stable=bool(p==\'RELEASE\' and target_supported(data) and inside(data) and loaded_support(data)>0 and max(f)<.05 and speed<.01 and angular<.1)\n        if phase==\'RELEASE_RETREAT\':\n            ok=ok and target_supported(data) and loaded_support(data)>0 and max(f)<.2 and speed<.01 and angular<.1\n        return bool(ok),stable,dict(force_N=list(map(float,f)),slip_mm=slip,speed=speed,angular=angular,inside=bool(inside(data)),support_N=float(loaded_support(data)),clearance_m=float(w.clearance(data)[0]),rejections=dict(rejects))\n    return inspect\n\ndef state(c):\n    spec=mujoco.mjtState.mjSTATE_INTEGRATION\n    x=np.empty(mujoco.mj_stateSize(c.m,spec),dtype=np.float64)\n    mujoco.mj_getState(c.m,c.d,x,spec)\n    return x\n\ndef fingerprint(x):\n    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()\n'
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)); t.replace(p)
def gate():
    assert Path.cwd()==R,'PROJECT_ROOT'
    assert os.environ.get('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE'
    assert not any('APPROVED' in k and ('HARDWARE' in k or 'SO101' in k) for k in os.environ),'HARDWARE_AUTH_ENV'
def frozen_files():
    f=H/'B421_07_FINAL_EVIDENCE.zip'; result={f:sha(f)}
    with zipfile.ZipFile(f) as z:
        rows=json.loads(z.read('MANIFEST.json')); assert len(rows)==56
        for row in rows:
            assert hashlib.sha256(z.read(row['archive'])).hexdigest()==row['sha256']
            if row['archive'].startswith('experiments/'):
                p=B/row['archive'].removeprefix('experiments/'); assert sha(p)==row['sha256']; result[p]=row['sha256']
    return result
def worker(out):
    gate(); cg=next(x.split(':',2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::')); cp=Path('/sys/fs/cgroup')/cg.lstrip('/')
    for name,cap in [('memory.max',6*1024**3),('memory.swap.max',512*1024**2)]:
        v=(cp/name).read_text().strip(); assert v.isdigit() and int(v)<=cap,'RESOURCE_LIMIT_NOT_ACTIVE '+name
    import numpy as np, mujoco, torch, pyarrow.parquet as pq
    from PIL import Image
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=5*1024**3,'GPU_MEMORY_LOW'
    frozen=frozen_files(); summary={'stage':'B425.03.5','status':'BLOCKED','simulation_stepped':False,'committed_steps':0,'trial_physics_steps':0,'hardware_access_attempted':False,'training_started':False,'active_scale':0.0,'results':[]}
    save(out/'SUMMARY.json',summary)
    global B422_OUTPUT
    B422_OUTPUT=str(out)
    # Definitions only, from the B424.07.1 accepted replay controller.
    exec(compile(CONTROLLER_SOURCE,'b424_safety_definitions','exec'),globals())
    frozen.update(protected)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION

    import io
    prior=Path.home()/'B423_02_3_4_RESULTS.zip'
    assert hashlib.sha256(prior.read_bytes()).hexdigest()=='4459d6c64ca26a7edfbc43b0c47c2c971ca274c7560352a8b52f46a433884faa','PRIOR_HASH'
    frozen[prior]=hashlib.sha256(prior.read_bytes()).hexdigest()
    with zipfile.ZipFile(prior) as zz:
        assert zz.testzip() is None
        prev_summary=json.loads(zz.read('SUMMARY.json'))
        assert prev_summary['status']=='EP18_BOUNDED_LIFT_PASS' and prev_summary['frozen_unchanged']
        with np.load(io.BytesIO(zz.read('EP18_C1_V0_LIFT_STATE.npz')),allow_pickle=False) as n:
            common=n['integration_state'].copy()
            model_hash=str(n['model_sha256'].item())
            expected_q=n['qpos'].copy()
            expected_ctrl=n['ctrl'].copy()
            expected_obj=n['object_xyz'].copy()
    model_path=B/'B410_1/EP18_LIVE_MODEL.mjb'
    assert sha(model_path)==model_hash,'MODEL_HASH'
    frozen[model_path]=model_hash
    snapshot_path=B/'B410_23/EP18_PRECONTACT_STATE.npz'
    frozen[snapshot_path]=sha(snapshot_path)
    def new_case():
        c=old.Case.__new__(old.Case)
        c.ep=18; c.w=w=old.prev.world(18,snapshot_path); c.m=m=w.m
        c.d=mujoco.MjData(m); c.trial=mujoco.MjData(m)
        c.q=np.array(w.qids); c.a=np.array(w.aids); c.vel=np.array([m.jnt_dofadr[j] for j in w.jids]); c.obj=w.object_id
        c.fixed={old.prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)}
        c.moving={old.prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)}
        w.pairs=[(a,b) for a,b in w.pairs if not ((a==c.obj and b in c.fixed|c.moving) or (b==c.obj and a in c.fixed|c.moving))]
        c.lo=np.array([m.jnt_range[j,0] for j in w.jids]); c.hi=np.array([m.jnt_range[j,1] for j in w.jids])
        assert all(m.jnt_limited[j] for j in w.jids)
        for i,a in enumerate(c.a):
            if m.actuator_ctrllimited[a]:
                c.lo[i]=max(c.lo[i],m.actuator_ctrlrange[a,0]); c.hi[i]=min(c.hi[i],m.actuator_ctrlrange[a,1])
        assert np.all(c.lo<c.hi)
        return c,w,m
    c,w,m=new_case()
    assert common.shape==(mujoco.mj_stateSize(m,spec),) and np.isfinite(common).all()
    def restore():
        c.d=mujoco.MjData(m); c.trial=mujoco.MjData(m)
        mujoco.mj_setState(m,c.d,common,spec); mujoco.mj_forward(m,c.d)
        assert np.array_equal(state(c),common),'STATE_RESTORE_MISMATCH'
        assert np.array_equal(c.d.qpos,expected_q) and np.array_equal(c.d.ctrl,expected_ctrl)
        assert np.allclose(c.d.geom_xpos[c.obj],expected_obj,rtol=0,atol=1e-9)
        f,opp,support,bad=c.metrics(c.d)
        tilt=float(np.degrees(np.arccos(np.clip(c.d.geom_xmat[c.obj].reshape(3,3)[2,2],-1,1))))
        assert np.isfinite(f).all() and min(f)>=.8 and max(f)<=12 and opp and not support and not bad and w.clearance(c.d)[0]>0 and tilt<=20,'INITIAL_GRASP_GATE'
        assert np.all(c.d.ctrl[c.a]>=c.lo-1e-8) and np.all(c.d.ctrl[c.a]<=c.hi+1e-8)
        return dict(force_N=f,tilt_deg=tilt,clearance_mm=float(w.clearance(c.d)[0]*1000),state_sha256=fingerprint(common))
    summary['initial']=restore()
    summary['simulation_stepped']=False
    c.ref=c.d.geom_xpos[c.obj]-c.d.geom_xpos[w.fid]
    c.ref_rotation=c.d.geom_xmat[w.fid].copy()
    c.z0=float(c.d.geom_xpos[c.obj,2])

    names=MAPPING['joint_order']; offsets=np.array([MAPPING['offsets_deg'][n] for n in names[:5]])
    assert list(w.qids)==list(range(6)) and list(w.aids)==list(range(6))
    for i,j in enumerate(w.jids):
        assert mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j)==names[i]
        assert int(m.actuator_trnid[c.a[i],0])==j and m.actuator_gear[c.a[i],0]==1
        assert m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE
        assert np.allclose(m.jnt_range[j],CONTRACT['joints'][i]['range'],rtol=0,atol=1e-12)
        assert np.allclose(m.actuator_ctrlrange[c.a[i]],CONTRACT['actuators'][i]['ctrlrange'],rtol=0,atol=1e-12)
    gl,gh=m.jnt_range[w.jids[5]].copy()
    def forward(x):
        x=np.asarray(x,dtype=float); assert x.shape[-1]==6 and np.isfinite(x).all(); y=x.copy(); y[...,:5]=np.deg2rad(x[...,:5]+offsets); y[...,5]=gl+x[...,5]/100*(gh-gl); return y
    def inverse(x):
        y=np.asarray(x,dtype=float).copy(); y[...,:5]=np.rad2deg(y[...,:5])-offsets; y[...,5]=(y[...,5]-gl)/(gh-gl)*100; return y
    # Verify actual jaw gap increases with the historical normalized opening command.
    fk=mujoco.MjData(m); gaps=[]
    for g in np.linspace(gl,gh,11):
        fk.qpos[:]=expected_q; fk.qpos[c.q[5]]=g; mujoco.mj_forward(m,fk); gaps.append(float(np.linalg.norm(fk.geom_xpos[w.fid]-fk.geom_xpos[w.mid])))
    info=json.loads((DATA/'meta/info.json').read_text()); assert info['features']['action']['names']==info['features']['observation.state']['names']==[n+'.pos' for n in names]
    dataset_states=[]
    counts={k:np.zeros(6,dtype=int) for k in ('action','observation.state')}; errs={k:0. for k in counts}; total=0
    for p in sorted((DATA/'data').rglob('*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=list(counts)):
            total+=batch.num_rows
            for k in counts:
                x=np.asarray(batch.column(batch.schema.get_field_index(k)).to_pylist(),dtype=float);
                if k=='observation.state': dataset_states.append(x.copy())
                y=forward(x); errs[k]=max(errs[k],float(np.max(np.abs(inverse(y)-x)))); counts[k]+=np.sum((y<c.lo-1e-8)|(y>c.hi+1e-8),axis=0)
    map_report=dict(frames=total,roundtrip_max_error=errs,outside_current_intersection={k:v.tolist() for k,v in counts.items()},joint_names=names,lo=c.lo.tolist(),hi=c.hi.tolist(),gripper_gap_m=gaps,gripper_endpoint_increases=gaps[-1]>gaps[0],gripper_monotonic=bool(np.all(np.diff(gaps)>=-1e-7)))
    save(out/'MAPPING_AUDIT.json',map_report)
    assert total==26923 and max(errs.values())<1e-5 and map_report['gripper_monotonic'] and map_report['gripper_endpoint_increases'],'MAPPING_GATE'
    # Historical rows outside the current scene are reported, never executed. Runtime commands are strictly bounded.
    summary['mapping_math_pass']=True; summary['all_dataset_rows_within_limits']=not any(v.any() for v in counts.values()); save(out/'SUMMARY.json',summary)
    assert sha(model_path)==CONTRACT['model_sha256']
    # Paired static observation ablation; no physical stepping at synthetic poses.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds=LeRobotDataset(repo_id='local/so101_pick_place_left_to_right_final75',root=DATA)
    model=SmolVLAPolicy.from_pretrained(str(CK),local_files_only=True).to('cuda').eval()
    pre,post=make_pre_post_processors(model.config,pretrained_path=str(CK))
    assert model.config.chunk_size==50 and model.config.max_action_dim==32
    records=[]
    for p in sorted((DATA/'data').rglob('*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=['index','episode_index','frame_index','observation.state','action']):
            records.extend(batch.to_pylist())
    records.sort(key=lambda r:r['index'])
    assert len(records)==26923 and [r['index'] for r in records]==list(range(len(ds)))
    states=np.asarray([r['observation.state'] for r in records],dtype=float)
    actions=np.asarray([r['action'] for r in records],dtype=float)
    assert states.shape==actions.shape==(26923,6) and np.isfinite(states).all() and np.isfinite(actions).all()
    assert np.all(forward(states)>=c.lo-1e-8) and np.all(forward(states)<=c.hi+1e-8)
    base_state=inverse(expected_q[c.q]); stdev=np.maximum(states.std(0),1e-6)
    distances=np.sqrt(np.mean(((states-base_state)/stdev)**2,axis=1))
    wrist=base_state[4]; equivalents=[]
    for turns in (-2,-1,0,1,2):
        val=wrist+360*turns; rad=float(np.deg2rad(val+offsets[4]))
        equivalents.append(dict(turns=turns,dataset_deg=float(val),within_joint_limits=bool(c.lo[4]<=rad<=c.hi[4]),within_dataset_range=bool(states[:,4].min()<=val<=states[:,4].max())))
    save(out/'STATE_DOMAIN.json',dict(frozen_state=base_state.tolist(),dataset_min=states.min(0).tolist(),dataset_max=states.max(0).tolist(),nearest_index=int(distances.argmin()),nearest_standardized_rms=float(distances.min()),wrist_periodic_candidates=equivalents,physical_calibration_proven=False))
    # Static qpos assignment is for observation/FK ablation only, never a valid grasp reset.
    geom=mujoco.MjData(m); scratch=mujoco.MjData(m)
    def set_pose(data,x):
        mujoco.mj_setState(m,data,common,spec)
        data.qpos[c.q]=forward(x); data.qvel[:]=0; data.ctrl[c.a]=forward(x)
        mujoco.mj_forward(m,data)
        assert np.allclose(inverse(data.qpos[c.q]),x,rtol=0,atol=1e-8)
    def jaw_z(x):
        set_pose(scratch,x); return float(scratch.geom_xpos[w.fid,2])
    episodes=sorted(set(r['episode_index'] for r in records)); selected=[]
    for ep in (episodes[0],episodes[len(episodes)//2],episodes[-1]):
        ids=[r['index'] for r in records if r['episode_index']==ep]
        assert len(ids)>=50 and ids==list(range(ids[0],ids[-1]+1))
        # Pick a representative observed upward segment, using recorded states only.
        candidates=[]
        for i in ids[:-49:5]:
            z0=jaw_z(states[i]); gain=jaw_z(states[i+30])-z0
            candidates.append((gain,i))
        gain,i=max(candidates); selected.append(dict(episode=int(ep),index=i,frame=int(records[i]['frame_index']),demo_state_jaw_delta_30_mm=1000*gain))
    save(out/'SELECTION.json',selected)
    arrays={}; rows=[]; renderer=mujoco.Renderer(m,height=480,width=640)
    try:
        for sel in selected:
            idx=sel['index']; x=states[idx]; sample=ds[idx]
            assert np.allclose(sample['observation.state'].detach().cpu().numpy(),x,rtol=0,atol=1e-5),'DATASET_INDEX_MISMATCH'
            task=sample.get('task'); assert isinstance(task,str) and task.strip(),'DATASET_TASK_MISSING'
            set_pose(geom,x); sim={}; real={}
            for lab in ('front','wrist'):
                renderer.update_scene(geom,camera=lab+'_cam'); rgb=renderer.render().copy()
                assert rgb.shape==(480,640,3) and rgb.std()>0
                sim[lab]=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
                real[lab]=sample['observation.images.'+lab].detach().cpu().float()
                assert tuple(real[lab].shape)==(3,480,640) and torch.isfinite(real[lab]).all() and real[lab].min()>=0 and real[lab].max()<=1.00001
                Image.fromarray(rgb).save(out/f'{idx}_sim_{lab}.png')
                Image.fromarray((real[lab].permute(1,2,0).numpy()*255).round().clip(0,255).astype('uint8')).save(out/f'{idx}_real_{lab}.png')
            # Object position is the unchanged historical scene, not a reconstructed paired real object pose.
            forces,opp,support,bad=c.metrics(geom)
            sel['static_pose_diagnostics']=dict(force_N=[float(v) for v in forces],opposing=bool(opp),support=bool(support),bad_contact=bool(bad),clearance_m=float(w.clearance(geom)[0]),physical_initial_state_certified=False)
            sel['task']=task; sel['state']=x.tolist(); sel['demo_action_jaw_delta_30_mm']=1000*(jaw_z(actions[idx+29])-jaw_z(x))
            z0=jaw_z(x); predictions={}
            for label,f,wr in [('real',real['front'],real['wrist']),('real_repeat',real['front'],real['wrist']),('sim_front',sim['front'],real['wrist']),('sim_wrist',real['front'],sim['wrist']),('sim_both',sim['front'],sim['wrist'])]:
                seed=17; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); model.reset()
                noise=torch.randn((1,50,32),generator=torch.Generator().manual_seed(seed))
                obs={'observation.images.front':f.clone(),'observation.images.wrist':wr.clone(),'observation.state':torch.from_numpy(x.astype('float32')),'task':task}
                batch=pre(obs); assert any('language' in k for k in batch)
                with torch.inference_mode(): raw=model.predict_action_chunk(batch,noise=noise); act=post(raw.clone())
                a=act.detach().float().cpu().numpy(); assert a.shape==(1,50,6) and np.isfinite(a).all()
                a=a[0]; predictions[label]=a; arrays[f'{idx}_{label}']=a
                mapped=forward(a); valid=np.all((mapped>=c.lo-1e-8)&(mapped<=c.hi+1e-8),axis=1)
                dz=[1000*(jaw_z(t)-z0) if ok else None for t,ok in zip(a,valid)]
                finite=[v for v in dz if v is not None]
                row=dict(index=idx,episode=sel['episode'],condition=label,seed=seed,task=task,valid_fk_points=int(valid.sum()),jaw_delta_mm=dz,positive_jaw_points=sum(v>0 for v in finite),max_jaw_delta_mm=max(finite) if finite else None,mae_vs_recorded_actions=float(np.abs(a-actions[idx:idx+50]).mean()),mae_vs_real=float(np.abs(a-predictions['real']).mean()))
                rows.append(row); save(out/'PAIRED_RESULTS.json',rows); np.savez_compressed(out/'ACTION_CHUNKS.npz',**arrays)
                print('PAIR',idx,label,'FK_VALID',row['valid_fk_points'],'MAX_JAW_DZ_MM',row['max_jaw_delta_mm'],flush=True)
            sel['repeat_max_error']=float(np.abs(predictions['real']-predictions['real_repeat']).max())
            save(out/'SELECTION.json',selected)
    finally:
        renderer.close()
        summary.update(paired_observations=len(selected),predictions=len(rows),repeat_exact=sum(s.get('repeat_max_error')==0 for s in selected),dynamic_initial_state_certified=False,dynamic_test_status='DEFERRED_NO_CERTIFIED_IN_DISTRIBUTION_HELD_STATE',fk_scope='fixed jaw center height only; static object pose not reconstructed, no dynamic or task success claims',frozen_unchanged=all(sha(p)==h for p,h in frozen.items()),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        summary['status']='PAIRED_STATIC_AUDIT_COMPLETE' if len(rows)==15 and summary['repeat_exact']==3 and summary['frozen_unchanged'] else 'INCOMPLETE'
        save(out/'SUMMARY.json',summary)
    assert summary['frozen_unchanged']
def main():
    gate(); out=R/'outputs/B425_03_5'/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True)
    rc=None; error=None; frozen={}
    try:
        frozen=frozen_files(); mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024; assert mem>=8*1024**3 and shutil.disk_usage(R).free>=4*1024**3,'RESOURCE_GATE'
        env=dict(os.environ,MUJOCO_GL='egl',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        rc=subprocess.call(['systemd-run','--user','--scope','--quiet','-p','MemoryMax=6G','-p','MemorySwapMax=512M','-p','CPUQuota=200%','timeout','--kill-after=5s','300s',sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(out)],env=env)
    except Exception: error=traceback.format_exc()
    s=json.loads((out/'SUMMARY.json').read_text()) if (out/'SUMMARY.json').exists() else {}; s.update(worker_returncode=rc,parent_frozen_unchanged=bool(frozen) and all(sha(p)==h for p,h in frozen.items()),parent_error=error)
    if rc!=0 or not s['parent_frozen_unchanged']: s['status']='INCOMPLETE'; s['simulation_step_status']='CHECK_WORKER_RECORDS; may have stepped before failure'
    save(out/'SUMMARY.json',s); dest=H/'B425_03_5_RESULTS.zip'; tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(out))
        z.write(Path(__file__).resolve(),'run.py')
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    tmp.replace(dest); print(json.dumps(s,indent=2)); print('ARCHIVE:',dest)
if __name__=='__main__':
    if '--worker' in sys.argv:
        out=Path(sys.argv[-1])
        try: worker(out)
        except Exception: (out/'ERROR.txt').write_text(traceback.format_exc()); raise
    else: main()
