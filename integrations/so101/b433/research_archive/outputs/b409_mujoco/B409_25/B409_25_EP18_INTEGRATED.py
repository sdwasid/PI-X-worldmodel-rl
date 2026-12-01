import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"
SUBSTEPS = 30


ROOT = Path("outputs/b386_mujoco/b386_9_84")

SCENE = Path("/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml")

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B409_25/EP18")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = os.environ["B386_EXPECTED_HASH"]

assert SCENE.is_file()
assert DATA.is_file()

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

sys.path.insert(0, str(Path("outputs/b379_mujoco").resolve()))
from b379_act_sim_adapter import act_to_mujoco

# B409.13: geometry-constrained LIVE arm-only grasp IK (MuJoCo offline).
from scipy.optimize import least_squares
B13_TARGET_HEIGHT_M = 0.010
B13_FACE_OFFSET_M = 0.002
B13_FIXED_TARGET_TOL_MM = 8.0
B13_MOVING_AXIS_TOL_MM = 14.0
B13_REPLAN_OBJECT_DRIFT_M = 0.003
B13_MAX_REPLANS = 5
B13_REPLAN_INTERVAL = 12
B13_ARM_TRUST_RAD = 1.40
B13_SAFE_JOINT_STEP_RAD = 0.020

def b13_finger_geometry(m, d, object_gid):
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'fixed_jaw_sph_tip1')
    v = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'moving_jaw_sph_tip1')
    assert f >= 0 and v >= 0
    p = np.array(d.geom_xpos[object_gid], dtype=float).copy()
    R = np.array(d.geom_xmat[object_gid], dtype=float).reshape(3,3).copy()
    fp = np.array(d.geom_xpos[f], dtype=float).copy()
    vp = np.array(d.geom_xpos[v], dtype=float).copy()
    target_f = p + R @ np.array([0.0, -0.0175-float(m.geom_size[f,0])-B13_FACE_OFFSET_M, B13_TARGET_HEIGHT_M])
    f_local = R.T @ (fp-p)
    v_local = R.T @ (vp-p)
    fixed_error = float(np.linalg.norm(fp-target_f)*1000.0)
    # Compare open jaw's X/Z alignment to object's +Y face, not to the
    # impossible CLOSED-jaw center when the actuator is still open.
    moving_axis_error = float(np.linalg.norm((v_local - np.array([0,0,B13_TARGET_HEIGHT_M]))[[0,2]])*1000.0)
    opening_direction = float(np.dot(vp-fp, R[:,1]) / (np.linalg.norm(vp-fp)+1e-12))
    return {'object_xyz':p.tolist(), 'fixed_error_mm':fixed_error,
        'moving_axis_error_mm':moving_axis_error,
        'opening_direction':opening_direction,
        'fixed_local_mm':(f_local*1000.0).tolist(),
        'moving_local_mm':(v_local*1000.0).tolist(),
        'target_fixed':target_f, 'object_R':R, 'fixed_geom':f, 'moving_geom':v}

def b13_geometry_good(geo):
    return (geo['fixed_error_mm'] <= B13_FIXED_TARGET_TOL_MM
        and geo['moving_axis_error_mm'] <= B13_MOVING_AXIS_TOL_MM
        and geo['opening_direction'] >= 0.80
        and geo['moving_local_mm'][1] > 20.0)

def b13_plan_open(m, d, jids, qids, object_gid):
    """Trust-region IK for five arm DOFs, SIXTH jaw angle FIXED at measured opening.

    Probe copy only, no live state mutation; align target to measured object.
    Reject IK that improves a theoretical cost by jumping to a remote branch.
    """
    geo = b13_finger_geometry(m, d, object_gid)
    cur = np.asarray(d.qpos[qids], dtype=float).copy()
    probe = mujoco.MjData(m)
    probe.qpos[:] = d.qpos
    probe.qvel[:] = 0.0
    probe.ctrl[:] = d.ctrl
    lo, hi = [], []
    for i, j in enumerate(jids[:5]):
        if bool(m.jnt_limited[int(j)]):
            a,b = map(float,m.jnt_range[int(j)])
        else:
            a,b = -np.pi,np.pi
        lo.append(max(a+1e-5, float(cur[i])-B13_ARM_TRUST_RAD))
        hi.append(min(b-1e-5, float(cur[i])+B13_ARM_TRUST_RAD))
    lo=np.asarray(lo);hi=np.asarray(hi)
    if bool(np.any(lo>=hi)):
        return {'ok':False,'reason':'TRUST_REGION_EMPTY','geometry':geo}
    p = np.asarray(geo['object_xyz'])
    R = np.asarray(geo['object_R'])
    tf = np.asarray(geo['target_fixed'])
    f,v = geo['fixed_geom'],geo['moving_geom']
    x0 = np.clip(cur[:5],lo+1e-7,hi-1e-7)
    def metrics(q5):
        probe.qpos[qids[:5]] = q5
        probe.qpos[qids[5]] = cur[5]  # keep measured jaw OPEN
        mujoco.mj_forward(m,probe)
        fp = np.asarray(probe.geom_xpos[f]); vp = np.asarray(probe.geom_xpos[v])
        vl = R.T @ (vp-p)
        # Constrain fixed-side contact, moving finger trajectory (X/Z),
        # and jaw axis orientation in world coordinates.
        local_sep=R.T @ (vp-fp)
        return np.r_[ (fp-tf), vl[[0,2]] - np.array([0,B13_TARGET_HEIGHT_M]),
            local_sep[[0,2]]*0.5 ]
    def residual(q5):
        return np.r_[metrics(q5), (q5-cur[:5])*0.002]
    seeds=[x0]
    # Contact-window seed is used ONLY for offline IK; real movement is still
    # bounded by the original 0.02 rad/control-step and full MuJoCo physics.
    try:
        demo=np.asarray(act_to_mujoco(states[122],m),dtype=float)[:5]
        seeds.append(np.clip(demo,lo+1e-7,hi-1e-7))
    except (IndexError,KeyError,ValueError):
        pass
    for i in range(5):
        for delta in (-0.45,0.45):
            seed=x0.copy();seed[i]=np.clip(seed[i]+delta,lo[i]+1e-7,hi[i]-1e-7)
            seeds.append(seed)
    for i,j in ((0,1),(1,3),(0,3)):
        for sign in (-1,1):
            seed=x0.copy(); seed[i]=np.clip(seed[i]+sign*0.45,lo[i]+1e-7,hi[i]-1e-7)
            seed[j]=np.clip(seed[j]-sign*0.45,lo[j]+1e-7,hi[j]-1e-7)
            seeds.append(seed)
    candidates=[]
    for seed in seeds:
        sol=least_squares(residual,seed,bounds=(lo,hi),max_nfev=180,
                          xtol=1e-6,ftol=1e-6,gtol=1e-6)
        vec=metrics(sol.x)
        fixed_mm=float(np.linalg.norm(vec[:3])*1000)
        axis_mm=float(np.linalg.norm(vec[3:5])*1000)
        orientation_mm=float(np.linalg.norm(vec[5:])*2000)
        penalty=float(np.linalg.norm(sol.x-cur[:5]))
        q=np.r_[sol.x,cur[5]]
        candidates.append({'q':q.tolist(),'fixed_error_mm':fixed_mm,
            'moving_axis_error_mm':axis_mm,'orientation_error_mm':orientation_mm,
            'joint_change_rad':penalty,'optimizer_success':bool(sol.success),
            'score':fixed_mm+0.6*axis_mm+0.6*orientation_mm+1.5*penalty})
    # A lower weighted score cannot override hard geometric feasibility.
    # Choose from ALL feasible candidates first; otherwise preserve the
    # best diagnostic candidate but do not permit CLOSE or movement to it.
    feasible=[c for c in candidates if
        c['fixed_error_mm'] <= B13_FIXED_TARGET_TOL_MM and
        c['moving_axis_error_mm'] <= B13_MOVING_AXIS_TOL_MM and
        c['orientation_error_mm'] <= 12.0 and
        c['optimizer_success']]
    best=min(feasible if feasible else candidates,key=lambda x:x['score']).copy()
    best['ok']=bool(feasible)
    best['reason']='PASS' if feasible else 'NO_FEASIBLE_CANDIDATE_IN_BOUNDED_SEARCH'
    best['candidate_count']=len(candidates)
    best['feasible_candidate_count']=len(feasible)
    best['best_any_fixed_mm']=min(c['fixed_error_mm'] for c in candidates)
    best['best_any_axis_mm']=min(c['moving_axis_error_mm'] for c in candidates)
    best['best_any_orientation_mm']=min(c['orientation_error_mm'] for c in candidates)
    best['object_xyz_at_plan']=geo['object_xyz']
    return best


# B409.7 dynamic two-sided grasp planning; offline simulation only.
from scipy.optimize import least_squares
# Force remains a contact quality indicator, not a hard physical success claim.
B73_JAW_STEP_RAD = 0.0015
B73_JAW_TOTAL_LIMIT_RAD = 0.040
B73_FORCE_SOFT_CEILING_N = 12.0
B73_SLIP_INTERVENTION_STOP_MM = 4.0
B7_CONTACT_MIN_N = 0.8
B7_OPPOSING_DOT = -0.80
B7_ALIGN_STEP = 0.020
B7_CLOSE_STEP = 0.006
B7_ALIGN_START = 90
B7_ALIGN_TOL_RAD = 0.040
B7_ALIGN_TIMEOUT = 225  # arm-only alignment, bounded wall-clock
B7_CLOSE_TIMEOUT = 90    # relative to entering CLOSE
B7_GRASP_HEIGHTS_M = (0.010, 0.020)
B7_FINGER_BODY_NAMES = ('fixed_jaw_sph_tip1', 'moving_jaw_sph_tip1')

def b7_rotation(q):
    arr = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(arr, np.asarray(q, dtype=float))
    return arr.reshape(3, 3)

def b7_face(p_world, object_center, R, half):
    local = R.T @ (np.asarray(p_world) - object_center)
    axis = int(np.argmin(np.abs(np.abs(local) - half)))
    return ('+' if local[axis] >= 0 else '-') + 'XYZ'[axis]

def b7_valid_pair(contacts, center, quat, fixed_ids, moving_ids, object_gid):
    R=b7_rotation(quat)
    half=np.array([0.030, 0.0175, 0.0525])
    f=[]; v=[]
    for item in contacts:
        c=item['contact']; other=item['other']; force=item['force']
        if force < B7_CONTACT_MIN_N:
            continue
        n=np.asarray(c.frame, dtype=float).reshape(3,3)[0]
        # MuJoCo contact frame normal points geom1 -> geom2.
        if int(c.geom1)==object_gid:
            n=-n
        item=(b7_face(c.pos,center,R,half),n,force,int(other))
        if other in fixed_ids: f.append(item)
        if other in moving_ids: v.append(item)
    return any(
        ff[0]=='-Y' and vv[0]=='+Y'
        and float(np.dot(ff[1],vv[1])) <= B7_OPPOSING_DOT
        for ff in f for vv in v
    )

def b7_plan(m,d,jids,qids,object_gid):
    """Independent FK probes; no mutation of live MjData or scene."""
    gd=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n)
        for n in B7_FINGER_BODY_NAMES]
    assert min(gd)>=0
    test=mujoco.MjData(m)
    test.qpos[:]=d.qpos
    test.qvel[:]=0
    test.ctrl[:]=d.ctrl
    mujoco.mj_forward(m,test)
    obj_p=d.geom_xpos[object_gid].copy()
    obj_R=d.geom_xmat[object_gid].reshape(3,3).copy()
    # Seed IK from the recorded demonstration near the contact window,
    # not from the episode's distant initial arm pose.
    ref=np.asarray(act_to_mujoco(states[122],m),dtype=float).copy()
    lower=[];upper=[]
    for j in jids:
        if m.jnt_limited[j]:
            lo,hi=m.jnt_range[j]
        else:
            lo,hi=-np.pi,np.pi
        lower.append(lo);upper.append(hi)
    lower=np.asarray(lower);upper=np.asarray(upper)
    ref=np.clip(ref,lower+1e-5,upper-1e-5)
    candidate=[]
    for height in B7_GRASP_HEIGHTS_M:
        # sphere-center targets ~2mm away from both Y surfaces,
        # then close with measured jaw direction while keeping the arm steady.
        radius=[float(m.geom_size[g,0]) for g in gd]
        pF=obj_p+obj_R@np.array([0,-0.0175-radius[0]-0.002,height])
        pM=obj_p+obj_R@np.array([0,+0.0175+radius[1]+0.002,height])
        def residual(q):
            test.qpos[qids]=q
            mujoco.mj_forward(m,test)
            return np.r_[
                (test.geom_xpos[gd[0]]-pF)*1.0,
                (test.geom_xpos[gd[1]]-pM)*1.0,
                (q-ref)*0.0005,
            ]
        sol=least_squares(residual,ref,bounds=(lower,upper),max_nfev=250)
        test.qpos[qids]=sol.x
        mujoco.mj_forward(m,test)
        err=[float(np.linalg.norm(test.geom_xpos[g]-t)*1000)
             for g,t in zip(gd,[pF,pM])]
        candidate.append({'height_mm':height*1000,'q':sol.x.tolist(),
            'errors_mm':err,'cost':max(err),'optimizer_success':bool(sol.success)})
    best=min(candidate,key=lambda x:x['cost'])
    # Determine closure direction from the model's jaw opening response.
    test.qpos[qids]=ref
    mujoco.mj_forward(m,test)
    sep0=np.linalg.norm(test.geom_xpos[gd[0]]-test.geom_xpos[gd[1]])
    gidx=int(qids[5]); qplus=ref.copy();qminus=ref.copy()
    qplus[5]=min(upper[5]-1e-5,ref[5]+0.02)
    qminus[5]=max(lower[5]+1e-5,ref[5]-0.02)
    test.qpos[qids]=qplus;mujoco.mj_forward(m,test)
    sepplus=np.linalg.norm(test.geom_xpos[gd[0]]-test.geom_xpos[gd[1]])
    test.qpos[qids]=qminus;mujoco.mj_forward(m,test)
    sepminus=np.linalg.norm(test.geom_xpos[gd[0]]-test.geom_xpos[gd[1]])
    close_sign = 1.0 if sepplus<sepminus else -1.0
    best['close_sign']=close_sign
    best['jaw_separation_m_at_reference']=float(sep0)
    best['jaw_response_m_per_0p04rad']=float(sepplus-sepminus)
    return best,candidate


NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=float)

print("========== B388.5 GAP50 DYNAMIC REPLAY ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

# --------------------------------------------------
# 1. LOAD ACT EPISODE
# --------------------------------------------------

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(table["episode_index"].to_numpy(), dtype=int)
frames = np.asarray(table["frame_index"].to_numpy(), dtype=int)

indices = np.flatnonzero(eps == 18)
indices = indices[np.argsort(frames[indices])]

assert len(indices) == 359, f"FRAME_COUNT={len(indices)}"

states = np.asarray([
    table["observation.state"][int(i)].as_py()
    for i in indices
], dtype=float)

actions = np.asarray([
    table["action"][int(i)].as_py()
    for i in indices
], dtype=float)

assert states.shape == (359, 6)
assert actions.shape == (359, 6)
assert np.isfinite(states).all()
assert np.isfinite(actions).all()

print("\n========== 1. DATA ==========")
print("EPISODE: 18")
print("FRAMES:", len(actions))
print("STATE:", states.shape)
print("ACTION:", actions.shape)

# --------------------------------------------------
# 2. LOAD B386.70 CANDIDATE MODEL
# --------------------------------------------------

m = mujoco.MjModel.from_xml_path(str(SCENE))

m.opt.timestep = 0.0025
m.opt.iterations = 10

# B409.6.4: apply solref to object and floor.
_object_gid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)
assert _object_gid >= 0, "B409_OBJECT_GEOM_MISSING"

_floor_ids = []
for _gid in range(m.ngeom):
    _name = (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, _gid
        ) or ""
    )
    if "floor" in _name.lower():
        _floor_ids.append(_gid)

assert _floor_ids, "B409_FLOOR_GEOM_MISSING"

for _gid in [_object_gid] + _floor_ids:
    m.geom_solref[_gid, 0] = 0.01

assert abs(m.opt.timestep - 0.0025) < 1e-12
assert m.opt.iterations == 10

print("B409_TIMESTEP:", m.opt.timestep)
print("B409_ITERATIONS:", m.opt.iterations)
print("B409_SOLREF:", 0.01)
print("B409_FLOOR_GEOMS:", len(_floor_ids))


# B388.5: Disable gripper assembly mesh collisions only.
# Visual meshes remain visible. Primitive contact proxies remain active.

_b388_target_bodies = {
    "gripper",
    "moving_jaw_so101_v1",
}

_b388_disabled_meshes = []

_b388_proxy_names = {
    "fixed_jaw_box3",
    "fixed_jaw_sph_tip1",
    "moving_jaw_box1",
    "moving_jaw_sph_tip1",
}

_b388_proxy_before = {}

for _gid in range(m.ngeom):
    _gname = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, _gid
    ) or ""

    if _gname in _b388_proxy_names:
        _b388_proxy_before[_gname] = (
            int(m.geom_contype[_gid]),
            int(m.geom_conaffinity[_gid]),
        )

for _gid in range(m.ngeom):
    if int(m.geom_type[_gid]) != int(
        mujoco.mjtGeom.mjGEOM_MESH
    ):
        continue

    _bid = int(m.geom_bodyid[_gid])
    _body_name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_BODY, _bid
    ) or ""

    if _body_name not in _b388_target_bodies:
        continue

    _mid = int(m.geom_dataid[_gid])
    _mesh_name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_MESH, _mid
    ) or ""

    _b388_disabled_meshes.append({
        "geom_id": _gid,
        "body": _body_name,
        "mesh": _mesh_name,
    })

    m.geom_contype[_gid] = 0
    m.geom_conaffinity[_gid] = 0

assert _b388_disabled_meshes, "NO_GRIPPER_MESH_FOUND"

for _name, _before in _b388_proxy_before.items():
    _pid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, _name
    )
    assert _pid >= 0, _name

    _after = (
        int(m.geom_contype[_pid]),
        int(m.geom_conaffinity[_pid]),
    )

    assert _after == _before, (
        f"PROXY_COLLISION_CHANGED: {_name}"
    )

print("\n========== B388.5 COLLISION ABLATION ==========")
for _item in _b388_disabled_meshes:
    print("DISABLED MESH:", _item)

print("PRESERVED PRIMITIVE PROXIES:", _b388_proxy_before)
print("VISUAL MESHES: PRESERVED")
print("OTHER ROBOT GEOMETRY: UNCHANGED")


d = mujoco.MjData(m)

assert m.nu == 6
assert m.nq == 13

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, f"MISSING: {name}"
    return int(idx)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in NAMES
]

aids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in NAMES
])

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

for name, jid, aid in zip(NAMES, jids, aids):
    assert int(m.actuator_trnid[aid, 0]) == jid, name

object_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

fixed_pad_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip3"
)

moving_pad_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "moving_jaw_sph_tip3"
)

# ========== B390.3 CONTACT PAD SIZE ==========
PAD_RADIUS_MM = 3.0
for gid, name in [
    (fixed_pad_gid, "fixed_jaw_sph_tip3"),
    (moving_pad_gid, "moving_jaw_sph_tip3"),
]:
    assert m.geom_type[gid] == int(
        mujoco.mjtGeom.mjGEOM_SPHERE
    ), f"NOT_A_SPHERE: {name}"

    m.geom_size[gid, 0] = PAD_RADIUS_MM / 1000.0

print("B390.3 PAD RADIUS MM:", PAD_RADIUS_MM)
print("FIXED PAD RADIUS:", m.geom_size[fixed_pad_gid, 0])
print("MOVING PAD RADIUS:", m.geom_size[moving_pad_gid, 0])


fixed_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "gripper"
)

moving_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "moving_jaw_so101_v1"
)

jaw_bodies = {fixed_body, moving_body}
pad_ids = {fixed_pad_gid, moving_pad_gid}

# Confirm collision proxy configuration.
for name in [
    "moving_jaw_box2",
    "moving_jaw_box3",
]:
    gid = get_id(mujoco.mjtObj.mjOBJ_GEOM, name)
    assert m.geom_contype[gid] == 0
    assert m.geom_conaffinity[gid] == 0

print("\n========== 2. COLLISION MODEL ==========")
print("FIXED PAD:", fixed_pad_gid)
print("MOVING PAD:", moving_pad_gid)
print("BOX2/BOX3: DISABLED")

# --------------------------------------------------

# --------------------------------------------------
# B390.3: PAD-ONLY GRIPPER COLLISION
# --------------------------------------------------

pad_ids = {
    int(fixed_pad_gid),
    int(moving_pad_gid),
}

assert len(pad_ids) == 2

pad_body_ids = {
    int(m.geom_bodyid[gid])
    for gid in pad_ids
}

assert len(pad_body_ids) == 2

disabled_gripper_geom_names = []

for gid in range(m.ngeom):

    body_id = int(m.geom_bodyid[gid])

    if body_id not in pad_body_ids:
        continue

    if gid in pad_ids:
        continue

    name = mujoco.mj_id2name(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        gid,
    ) or str(gid)

    m.geom_contype[gid] = 0
    m.geom_conaffinity[gid] = 0

    disabled_gripper_geom_names.append(name)

for gid in pad_ids:
    assert int(m.geom_contype[gid]) != 0
    assert int(m.geom_conaffinity[gid]) != 0

print("\\n========== B390.3 PAD-ONLY COLLISION ==========")
print("FIXED PAD:", fixed_pad_gid)
print("MOVING PAD:", moving_pad_gid)
print("DISABLED NONPAD GEOMS:", disabled_gripper_geom_names)
print("PAD COLLISION: PRESERVED")
print("ENVIRONMENT COLLISION: UNCHANGED")

# B409.6.13: restore fingertip sphere contacts in memory only.
b613_fixed_ids = set()
b613_moving_ids = set()

for side, bucket in [
    ("fixed", b613_fixed_ids),
    ("moving", b613_moving_ids),
]:
    for index in (1, 2, 3):

        name = f"{side}_jaw_sph_tip{index}"
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            name,
        )

        assert gid >= 0, f"MISSING_TIP: {name}"

        assert int(m.geom_type[gid]) == int(
            mujoco.mjtGeom.mjGEOM_SPHERE
        ), f"NOT_SPHERE: {name}"

        expected_body = (
            fixed_body if side == "fixed" else moving_body
        )
        assert int(m.geom_bodyid[gid]) == expected_body

        m.geom_contype[gid] = 1
        m.geom_conaffinity[gid] = 1

        bucket.add(int(gid))

assert len(b613_fixed_ids) == 3
assert len(b613_moving_ids) == 3

print("B613_FIXED_PAD_IDS:", sorted(b613_fixed_ids))
print("B613_MOVING_PAD_IDS:", sorted(b613_moving_ids))
print("B613_PHYSICAL_CONTACTS: ENABLED")
print("B613_XML_MODIFIED: NO")


# 3. INITIALIZE ROBOT AND OBJECT
# --------------------------------------------------


# B390.3: isolate moving-pad friction
assert os.environ.get("ACTIVE_SCALE") == "0.0"

for geom_name, friction in [
    ("fixed_jaw_sph_tip3", 1.0),
    ("moving_jaw_sph_tip3", 2.0),
    ("b386_object_geom", 1.0),
]:
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, geom_name
    )
    assert gid >= 0, f"GEOM_NOT_FOUND: {geom_name}"

    m.geom_friction[gid, 0] = friction

    print(
        "B390.3 FRICTION:",
        geom_name,
        m.geom_friction[gid].tolist()
    )

mujoco.mj_resetData(m, d)

# ACT observation state -> MuJoCo control coordinates.
q0 = np.asarray(act_to_mujoco(states[0], m), dtype=float)

assert q0.shape == (6,)
assert np.isfinite(q0).all()

d.qpos[qids] = q0
d.qvel[:] = 0
d.ctrl[aids] = q0

# B389.6: isolated object-local Y offset experiment
# Offset: 0.0 mm

OBJECT_OFFSET_LOCAL_MM = np.array(
    [0.0, -2.0, 0.0],
    dtype=float,
)

# Locate the object's free joint.
object_body_id = int(m.geom_bodyid[object_gid])
object_free_joint_id = int(m.body_jntadr[object_body_id])
object_qposadr = int(m.jnt_qposadr[object_free_joint_id])

assert int(m.jnt_type[object_free_joint_id]) == int(
    mujoco.mjtJoint.mjJNT_FREE
)

# Preserve the original XML pose for reporting.
object_xml_qpos_original = d.qpos[
    object_qposadr:object_qposadr + 7
].copy()

# Convert object-local offset into world coordinates.
offset_local_m = OBJECT_OFFSET_LOCAL_MM / 1000.0

quat = d.qpos[
    object_qposadr + 3:object_qposadr + 7
].copy()

qw = float(quat[0])
qv = quat[1:]

offset_world_m = (
    offset_local_m
    + 2.0 * np.cross(
        qv,
        np.cross(qv, offset_local_m) + qw * offset_local_m,
    )
)

# Modify MuJoCo memory only.
d.qpos[
    object_qposadr:object_qposadr + 3
] += offset_world_m

print("B390.3 OFFSET LABEL: pad_only_y_pos2mm")
print("OBJECT_OFFSET_LOCAL_MM:", OBJECT_OFFSET_LOCAL_MM.tolist())
print("OBJECT_OFFSET_WORLD_MM:", (offset_world_m * 1000).tolist())

mujoco.mj_forward(m, d)

object_initial_xml = object_xml_qpos_original.copy()

# Let the robot and object settle.
for _ in range(100):
    mujoco.mj_step(m, d)

object_start = d.geom_xpos[object_gid].copy()
start_z = float(object_start[2])

print("\n========== 3. INITIAL POSE ==========")
print("ROBOT_Q0:", q0.tolist())
print("OBJECT_XML_QPOS:", object_initial_xml.tolist())
print("OBJECT_SETTLED:", object_start.tolist())


# B409.7: make a geometry-consistent two-sided entry plan before episode control.
b7_plan_best,b7_plan_candidates=b7_plan(m,d,jids,qids,object_gid)
b7_plan_ok=(b7_plan_best['cost'] <= 5.0)
b7_stage='ACT' if b7_plan_ok else 'PLAN_INFEASIBLE'
b7_close_cmd=None
b73_hold_close_total=0.0
b73_hold_close_steps=0
b73_last_fixed_force=0.0
b73_last_moving_force=0.0
b73_last_slip=0.0
b73_close_block_reason=None
b73_first_opposing_loss_step=None
b73_first_both_loss_step=None
b7_pair_streak=0
b7_pair_frames=0
b7_align_reached_step=None
b7_close_start_step=None
b7_closed_step=None
b7_align_max_error_rad=None
b7_align_joint_error_deg=None
b7_align_failure_joint=None
b7_latch_geometry_ok=False
b7_grasp_plan_error_mm=b7_plan_best['cost']
# Per-episode live grasp plan, not derived from stale demonstration seed.
b13_last_plan_object=None
b13_last_plan_step=-1000
b13_replans=0
b13_target=None
b13_plan_history=[]
b13_last_plan_status='NOT_STARTED'
b13_failure_reason=None
b13_align_geometry=None

print('B409_7_GRASP_PLAN:',json.dumps({'feasible':b7_plan_ok,
    'best':b7_plan_best,'candidates':b7_plan_candidates}))

# --------------------------------------------------
# 4. DYNAMIC ACT REPLAY
# --------------------------------------------------

records = []
tracking_errors = []

pad_frames = {
    "fixed": 0,
    "moving": 0,
    "both": 0,
}

jaw_contact_frames = 0
nonpad_jaw_frames = 0
support_contact_frames = 0
other_contact_frames = 0

max_force = 0.0
object_max_z = start_z
finite = True

# B389.2: balanced bilateral force latch
MIN_PAD_FORCE_N = 8.0
MAX_PAD_FORCE_RATIO = 2.0
STABLE_CONTACT_FRAMES = 1  # geometric gate already requires 2 consecutive valid frames
POST_LATCH_CLOSE_BIAS_RAD = 0.0

gripper_latched = False
gripper_latch_step = None
gripper_latch_target = None

gripper_latch_anchor_local = None
fixed_pad_anchor_object_local = None
moving_pad_anchor_object_local = None
max_fixed_pad_material_slip_mm = 0.0
max_moving_pad_material_slip_mm = 0.0

gripper_latch_object_xyz = None
object_displacement_at_latch_mm = None

balanced_contact_streak = 0
max_relative_slip_mm = 0.0

# B409.6.11 guarded grasp-and-lift state machine.
B611_HOLD_FRAMES = 10
B611_LIFT_HEIGHT_M = 0.060
B611_LIFT_SPEED_M_PER_FRAME = 0.0005
B611_MAX_SLIP_MM = 5.0
B611_MAX_DQ_RAD = 0.012

b619_rot_ref = None
b8_stable_tail = 0
b8_terminal_verified = False
b611_phase = "APPROACH"
b611_abort_reason = None
b611_hold_frames = 0
b611_loss_streak = 0
b611_lift_reference = None
b611_lift_progress = 0.0
b611_max_lift_progress = 0.0
b611_lift_start_object_z = None
b612_hold_q = None
b611_max_object_rise_mm = 0.0
b611_phase_counts = {}



def shoulder_pan_offset(frame):
    return 0.0


# B409.21: offline predictive collision gate. Never change source XML.
b21_first_blocked = None
b21_preflight_events = []
b22_decisions = []
b24_scan = None
# B409.25: exact frozen B24 four-step candidate, executed only after stall.
import re as b25_re
b25_path = ['J3_P','J2_M','J1_P','GOAL']
b25_path_index = 0
b25_path_started_step = None
b25_path_executed = []
b25_path_rejected = None
b25_path_failed = False
b25_max_drift_mm = 0.0
b25_first_unexpected_contact = None
b25_steps_with_zero_alpha = 0
b25_initial_object_pos = None
b25_total_guard_checks = 0
b25_env_clearance_checks = 0
b25_original_scan_done = False
b21_hold_active = False
b21_hold_q = None
b21_object90 = None
b21_probe = mujoco.MjData(m)
b21_state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
b21_state = np.zeros(mujoco.mj_stateSize(m, b21_state_spec), dtype=float)

for step, action in enumerate(actions):

    ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert ctrl.shape == (6,)
    assert np.isfinite(ctrl).all()

    # ACT is used only before a verified grasp.
    # All post-latch commands are guarded and simulation-only.
    if gripper_latched:
        ctrl[5] = gripper_latch_target - (
            0.0 if b611_phase in ("HOLD", "LIFT") else 0.0
        )

        if b611_phase == "HOLD":
            assert b612_hold_q is not None
            ctrl[:5] = b612_hold_q.copy()

        elif b611_phase in ("ABORT", "COMPLETE"):
            ctrl[:5] = d.qpos[qids[:5]].copy()

        elif b611_phase == "LIFT":
            assert b611_lift_reference is not None
            assert b619_rot_ref is not None

            ee = d.xpos[fixed_body].copy()
            R = d.xmat[fixed_body].reshape(3, 3).copy()

            target = b611_lift_reference.copy()
            target[2] += b611_lift_progress

            # Keep the original XY position while lifting vertically.
            pos_error = np.clip(
                target - ee,
                -0.003,
                0.003,
            )

            # Small-angle orientation error in world coordinates.
            rot_error = 0.5 * (
                np.cross(R[:, 0], b619_rot_ref[:, 0])
                + np.cross(R[:, 1], b619_rot_ref[:, 1])
                + np.cross(R[:, 2], b619_rot_ref[:, 2])
            )

            rot_error = np.clip(
                rot_error, -0.05, 0.05
            )

            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))

            mujoco.mj_jacBody(
                m, d, jacp, jacr, fixed_body
            )

            dofs = [
                int(m.jnt_dofadr[j])
                for j in jids[:5]
            ]

            # Weighted 6D task for a five-joint arm.
            orientation_weight = 0.06

            J = np.vstack([
                jacp[:, dofs],
                orientation_weight * jacr[:, dofs],
            ])

            e = np.concatenate([
                pos_error,
                orientation_weight * rot_error,
            ])

            damping = 0.01

            dq = np.linalg.solve(
                J.T @ J + damping**2 * np.eye(5),
                J.T @ e,
            )

            dq = np.clip(
                dq,
                -B611_MAX_DQ_RAD,
                B611_MAX_DQ_RAD,
            )

            q_target = d.qpos[qids[:5]].copy() + dq

            for i in range(5):
                jid = int(jids[i])
                aid = int(aids[i])

                if m.jnt_limited[jid]:
                    lo, hi = m.jnt_range[jid]
                    q_target[i] = np.clip(q_target[i], lo, hi)

                if m.actuator_ctrllimited[aid]:
                    lo, hi = m.actuator_ctrlrange[aid]
                    q_target[i] = np.clip(q_target[i], lo, hi)

            ctrl[:5] = q_target

        # Do not modify the gripper beyond the verified latch target.
        aid = int(aids[5])
        if m.actuator_ctrllimited[aid]:
            lo, hi = m.actuator_ctrlrange[aid]
            ctrl[5] = np.clip(ctrl[5], lo, hi)


    ctrl[0] += np.deg2rad(
        shoulder_pan_offset(step + 1)
    )

    # B409.7: ACT approach -> dual-face alignment -> guarded closure.
    if not gripper_latched and b7_plan_ok:
        if b7_stage=='ACT' and step+1>=B7_ALIGN_START:
            b7_stage='ALIGN'
        if b7_stage=='ALIGN':
            cur=d.qpos[qids].copy()
            g=b13_finger_geometry(m,d,object_gid)
            obj=np.asarray(g['object_xyz'],dtype=float)
            drift=(float(np.linalg.norm(obj-b13_last_plan_object))
                if b13_last_plan_object is not None else float('inf'))
            if (b13_last_plan_object is None or
                (drift>B13_REPLAN_OBJECT_DRIFT_M
                 and b13_replans<B13_MAX_REPLANS
                 and step+1-b13_last_plan_step>=B13_REPLAN_INTERVAL)):
                candidate=b13_plan_open(m,d,jids,qids,object_gid)
                b13_replans+=1
                b13_last_plan_step=step+1
                b13_last_plan_object=obj.copy()
                b13_plan_history.append({'step':step+1,**candidate})
                print('B409_13_PLAN:',json.dumps({'step':step+1,'ok':candidate['ok'],
                    'reason':candidate['reason'],'fixed_error_mm':candidate.get('fixed_error_mm'),
                    'moving_axis_error_mm':candidate.get('moving_axis_error_mm'),
                    'orientation_error_mm':candidate.get('orientation_error_mm'),
                    'joint_change_rad':candidate.get('joint_change_rad'),
                    'candidate_count':candidate.get('candidate_count'),
                    'current_geometry_fixed_mm':g['fixed_error_mm'],
                    'current_geometry_moving_axis_mm':g['moving_axis_error_mm']}),flush=True)
                if candidate['ok']:
                    b13_target=np.asarray(candidate['q'],dtype=float)
                    b13_last_plan_status='PASS'
                    # Keep original contact-tested closing sign unchanged.
                    b7_plan_best['q']=b13_target.tolist()
                else:
                    b13_last_plan_status=candidate['reason']
                    # Never silently discard a previously feasible target. Keep
                    # it ONLY when currently evaluated, measured geometry is
                    # already within the strict B13 entry region. Otherwise
                    # stop safely: stale targets must not initiate closure.
                    if b13_target is not None and b13_geometry_good(g):
                        b13_last_plan_status='RETAIN_PREVIOUS_VERIFIED_GEOMETRY'
                    else:
                        b13_target=None
            if b13_target is None:
                b7_stage='B13_PLAN_INFEASIBLE'
                b13_failure_reason=b13_last_plan_status
                ctrl[:6]=cur
            else:
                tgt=np.asarray(b13_target,dtype=float)
                err=tgt-cur
                ctrl[:5]=cur[:5]+np.clip(err[:5],-B13_SAFE_JOINT_STEP_RAD,B13_SAFE_JOINT_STEP_RAD)
                ctrl[5]=cur[5]
                for i in range(6):
                    jid=int(jids[i]);aid=int(aids[i])
                    if m.jnt_limited[jid]:
                        ctrl[i]=np.clip(ctrl[i],*m.jnt_range[jid])
                    if m.actuator_ctrllimited[aid]:
                        ctrl[i]=np.clip(ctrl[i],*m.actuator_ctrlrange[aid])
                b7_align_max_error_rad=float(np.max(np.abs(err[:5])))
                b7_align_joint_error_deg=np.rad2deg(err[:5]).tolist()
                # JOINT agreement alone is not enough; require *measured* geometry.
                if b7_align_max_error_rad<=B7_ALIGN_TOL_RAD and b13_geometry_good(g):
                    b7_stage='CLOSE'
                    b7_align_reached_step=step+1
                    b7_close_start_step=step+1
                    b7_close_cmd=float(cur[5])
                    b13_align_geometry=g
                    print('B409_13_GEOMETRY_ALIGN_PASS:',json.dumps({'step':step+1,
                        'fixed_error_mm':g['fixed_error_mm'],
                        'moving_axis_error_mm':g['moving_axis_error_mm'],
                        'opening_direction':g['opening_direction']}),flush=True)
                elif step+1>=B7_ALIGN_TIMEOUT:
                    b7_stage='ALIGN_TIMEOUT'
                    b7_align_failure_joint=int(np.argmax(np.abs(err[:5])))
                    b13_failure_reason='ALIGN_GEOMETRY_OR_JOINT_TIMEOUT'
                    print('B409_13_ALIGN_BLOCKED:',json.dumps({'step':step+1,
                        'joint_error_deg':b7_align_joint_error_deg,
                        'fixed_error_mm':g['fixed_error_mm'],
                        'moving_axis_error_mm':g['moving_axis_error_mm'],
                        'opening_direction':g['opening_direction']}),flush=True)
        elif b7_stage=='CLOSE':
            b13_live=b13_finger_geometry(m,d,object_gid)
            if (not b13_geometry_good(b13_live)
                and not bool(b73_last_fixed_force>0.0 or b73_last_moving_force>0.0)):
                b7_stage='B13_GEOMETRY_LOST_BEFORE_CONTACT'
                b13_failure_reason='LIVE_CONTACT_ENTRY_GEOMETRY_LOST'
                ctrl[:6]=d.qpos[qids].copy()
                print('B409_13_CLOSE_BLOCKED:',json.dumps({'step':step+1,
                    'fixed_error_mm':b13_live['fixed_error_mm'],
                    'moving_axis_error_mm':b13_live['moving_axis_error_mm']}),flush=True)
            else:
                # Measured closing sign from fingertip distance derivative.
                # Maintain model's pose while moving the jaw gradually.
                ctrl[:5]=np.asarray(b7_plan_best['q'][:5],dtype=float)
                if b7_close_cmd is None:
                    b7_close_cmd=float(d.qpos[qids[5]])
                b7_close_cmd+=b7_plan_best['close_sign']*B7_CLOSE_STEP
                j=int(jids[5]);a=int(aids[5])
                lo=max(m.jnt_range[j,0],m.actuator_ctrlrange[a,0])
                hi=min(m.jnt_range[j,1],m.actuator_ctrlrange[a,1])
                b7_close_cmd=float(np.clip(b7_close_cmd,lo,hi))
                ctrl[5]=b7_close_cmd
                if b7_close_start_step is not None and (step+1-b7_close_start_step)>=B7_CLOSE_TIMEOUT:
                    b7_stage='CLOSE_TIMEOUT'
        elif b7_stage in ('ALIGN_TIMEOUT','CLOSE_TIMEOUT','B13_PLAN_INFEASIBLE','B13_GEOMETRY_LOST_BEFORE_CONTACT'):
            ctrl[:6]=d.qpos[qids].copy()
    if not gripper_latched and not b7_plan_ok:
        ctrl[:6]=d.qpos[qids].copy()

    # B409.7.3: maintain a *limited* jaw closing command during HOLD.
    # This changes only the jaw actuator target; physical contact feedback
    # and all original HOLD/LIFT abort gates remain active.
    if gripper_latched and b611_phase in ('HOLD','LIFT'):
        b73_can_close=(
            b73_hold_close_total < B73_JAW_TOTAL_LIMIT_RAD
            and max(b73_last_fixed_force,b73_last_moving_force) < B73_FORCE_SOFT_CEILING_N
            and b73_last_slip < B73_SLIP_INTERVENTION_STOP_MM
        )
        if b73_can_close:
            b73_increment=min(B73_JAW_STEP_RAD,
                B73_JAW_TOTAL_LIMIT_RAD-b73_hold_close_total)
            b73_cmd=(float(gripper_latch_target)
                + float(b7_plan_best['close_sign'])
                * b73_increment)
            j=int(jids[5]);a=int(aids[5])
            lo=max(float(m.jnt_range[j,0]),float(m.actuator_ctrlrange[a,0]))
            hi=min(float(m.jnt_range[j,1]),float(m.actuator_ctrlrange[a,1]))
            b73_cmd=float(np.clip(b73_cmd,lo,hi))
            b73_actual_increment=abs(b73_cmd-float(gripper_latch_target))
            if b73_actual_increment > 1e-8:
                b73_hold_close_total+=b73_actual_increment
                b73_hold_close_steps+=1
            else:
                b73_close_block_reason='JAW_CONTROL_LIMIT_REACHED'
            ctrl[5]=b73_cmd
            gripper_latch_target=b73_cmd
        else:
            if b73_hold_close_total >= B73_JAW_TOTAL_LIMIT_RAD-1e-8:
                b73_close_block_reason='CLOSURE_INCREMENT_CAP'
            elif max(b73_last_fixed_force,b73_last_moving_force) >= B73_FORCE_SOFT_CEILING_N:
                b73_close_block_reason='CONTACT_FORCE_SOFT_CEILING'
            else:
                b73_close_block_reason='SLIP_INTERVENTION_STOP'

    # B409.21: collision preflight; applies ONLY at/after Step 90 in simulation.
    # This is a one-control-frame look-ahead. It never sets model contact
    # filtering or relaxes a force/slip threshold.
    b21_step = step + 1
    if b21_step == 90:
        b21_object90 = np.asarray(d.geom_xpos[object_gid],dtype=float).copy()
    # B409.22: local line-search along the original command. Predict every
    # physics substep, reject any robot-object contact, no force masking.
    if b21_step >= 90:
        b22_hold=np.asarray(d.qpos[qids],dtype=float).copy()
        b22_desired=np.asarray(ctrl[:6],dtype=float).copy()
        b22_selected=None
        b22_selected_alpha=None
        b22_rejection=[]
        for b22_alpha in (1.0,0.75,0.50,0.25,0.10,0.0):
            b22_trial=b22_hold + b22_alpha*(b22_desired-b22_hold)
            for b22_i in range(6):
                b22_jid,b22_aid=int(jids[b22_i]),int(aids[b22_i])
                if m.jnt_limited[b22_jid]:
                    b22_trial[b22_i]=np.clip(b22_trial[b22_i],*m.jnt_range[b22_jid])
                if m.actuator_ctrllimited[b22_aid]:
                    b22_trial[b22_i]=np.clip(b22_trial[b22_i],*m.actuator_ctrlrange[b22_aid])
            mujoco.mj_getState(m,d,b21_state,b21_state_spec)
            mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
            b21_probe.ctrl[:]=d.ctrl[:]
            b21_probe.ctrl[aids]=b22_trial
            mujoco.mj_forward(m,b21_probe)
            b22_collision=None
            for b22_sub in range(SUBSTEPS):
                mujoco.mj_step(m,b21_probe)
                for b22_ci in range(b21_probe.ncon):
                    b22_c=b21_probe.contact[b22_ci]
                    b22_g1,b22_g2=int(b22_c.geom1),int(b22_c.geom2)
                    if object_gid not in (b22_g1,b22_g2):
                        continue
                    b22_other=b22_g2 if b22_g1==object_gid else b22_g1
                    if int(m.geom_bodyid[b22_other])==0:
                        continue
                    b22_name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,b22_other) or str(b22_other)
                    b22_force=np.zeros(6)
                    mujoco.mj_contactForce(m,b21_probe,b22_ci,b22_force)
                    # Only during intentional grasp phases may pad-object
                    # contact be expected. During ALIGN all are forbidden.
                    b25_grasp_phase=(b7_stage in ('CLOSE','LATCHED') or
                        gripper_latched or b611_phase in ('HOLD','LIFT','COMPLETE'))
                    if b25_grasp_phase and b22_name.startswith(
                        ('fixed_jaw_sph_tip','moving_jaw_sph_tip')):
                        continue
                    b22_collision={'step':b21_step,'substep':b22_sub+1,'geom':b22_name,
                        'force_n':round(float(np.linalg.norm(b22_force[:3])),5)}
                    break
                if b22_collision is not None:break
            if b22_collision is None:
                b22_selected=b22_trial
                b22_selected_alpha=float(b22_alpha)
                break
            b22_rejection.append({'alpha':b22_alpha,**b22_collision})
        if b22_rejection and b21_first_blocked is None:
            b21_first_blocked=dict(b22_rejection[0])
        # B409.24: look ahead three control frames along bounded alternate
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
        # B409.25: the B409.24 branch search has now completed in the
        # CURRENT live state, at the first stalled ALIGN command. Run its
        # frozen four commands on d, but only after a fresh preflight.
        if b24_scan is not None and not b25_original_scan_done:
            b25_original_scan_done = True
            b25_path_started_step = b21_step
            b25_initial_object_pos = np.asarray(d.geom_xpos[object_gid],dtype=float).copy()
            assert b24_scan['best_path'] == b25_path, 'BRANCH_PATH_CHANGED'
            print('B409_25_DETOUR_START:',json.dumps({'step':b21_step,'path':b25_path}),flush=True)
        if (b25_original_scan_done and not b25_path_failed and
            b25_path_index < len(b25_path) and b7_stage == 'ALIGN'):
            b25_name=b25_path[b25_path_index]
            b25_trial=np.asarray(d.qpos[qids],dtype=float).copy()
            if b25_name=='GOAL':
                b25_trial[:5]+=np.clip(b22_desired[:5]-b25_trial[:5],-0.02,0.02)
            else:
                b25_m=b25_re.fullmatch(r'J([0-4])_([PM])',b25_name)
                assert b25_m, f'UNEXPECTED_DETOUR_COMMAND_{b25_name}'
                b25_joint=int(b25_m.group(1))
                b25_trial[b25_joint]+=(0.02 if b25_m.group(2)=='P' else -0.02)
            for b25_i in range(6):
                b25_jid,b25_aid=int(jids[b25_i]),int(aids[b25_i])
                if m.jnt_limited[b25_jid]:
                    b25_trial[b25_i]=np.clip(b25_trial[b25_i],*m.jnt_range[b25_jid])
                if m.actuator_ctrllimited[b25_aid]:
                    b25_trial[b25_i]=np.clip(b25_trial[b25_i],*m.actuator_ctrlrange[b25_aid])
            mujoco.mj_getState(m,d,b21_state,b21_state_spec)
            mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
            b21_probe.ctrl[:]=d.ctrl[:]
            b21_probe.ctrl[aids]=b25_trial
            mujoco.mj_forward(m,b21_probe)
            # All robot/object contacts are disallowed during ALIGN.
            # Also reject NEW robot--world/table/container contacts (relative
            # to contacts already present at the start of the trial).
            def b25_robot_environment_pairs(state):
                pairs=set()
                for ci in range(state.ncon):
                    c=state.contact[ci]
                    g1,g2=int(c.geom1),int(c.geom2)
                    b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
                    if object_gid in (g1,g2):continue
                    if (b1==0) != (b2==0):pairs.add(tuple(sorted((g1,g2))))
                return pairs
            b25_existing_env=b25_robot_environment_pairs(d)
            b25_bad=None;b25_trial_drift=0.0
            for b25_sub in range(SUBSTEPS):
                mujoco.mj_step(m,b21_probe)
                b25_total_guard_checks+=1
                b25_trial_drift=max(b25_trial_drift,float(np.linalg.norm(
                    b21_probe.geom_xpos[object_gid]-b25_initial_object_pos)*1000.0))
                if b25_trial_drift>1.0:
                    b25_bad={'substep':b25_sub+1,'reason':'OBJECT_DRIFT_GT_1MM',
                             'drift_mm':b25_trial_drift};break
                for b25_ci in range(b21_probe.ncon):
                    b25_c=b21_probe.contact[b25_ci]
                    g1,g2=int(b25_c.geom1),int(b25_c.geom2)
                    if object_gid not in (g1,g2):continue
                    gother=g2 if g1==object_gid else g1
                    if int(m.geom_bodyid[gother])==0:continue
                    b25_bad={'substep':b25_sub+1,'reason':'ROBOT_OBJECT_CONTACT',
                         'geom':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,gother)};break
                if b25_bad is not None:break
                b25_env_clearance_checks+=1
                extra=b25_robot_environment_pairs(b21_probe)-b25_existing_env
                if extra:
                    b25_bad={'substep':b25_sub+1,'reason':'NEW_ROBOT_ENV_CONTACT',
                             'geom_pairs':[list(x) for x in sorted(extra)]};break
            if b25_bad is not None:
                b25_path_failed=True
                b25_path_rejected={'step':b21_step,'name':b25_name,**b25_bad}
                # Never execute a rejected detour command.
                print('B409_25_DETOUR_REJECTED:',json.dumps(b25_path_rejected),flush=True)
            else:
                b22_selected=b25_trial
                b22_selected_alpha=-1.0  # explicit detour marker
                b25_path_executed.append({'step':b21_step,'name':b25_name,
                    'object_drift_mm_preview':b25_trial_drift})
                b25_path_index+=1
                b25_max_drift_mm=max(b25_max_drift_mm,b25_trial_drift)
                print('B409_25_DETOUR_EXECUTE:',json.dumps(b25_path_executed[-1]),flush=True)
        # If the explicit safe detour is blocked, hold rather than silently
        # overriding the failed path with an unvalidated jump.
        if b25_path_failed and b7_stage=='ALIGN':
            b22_selected=b22_hold.copy()
            b22_selected_alpha=0.0
        # Protect AGAINST NEW robot-environment collision on the ordinary
        # line-search selection as well; old B22 guarded only robot-object.
        # For CLOSE/HOLD/LIFT, intended pad contacts must remain available:
        # reject new environment contacts, but not object contacts.
        if b22_selected is not None and b21_step>=90:
            mujoco.mj_getState(m,d,b21_state,b21_state_spec)
            mujoco.mj_setState(m,b21_probe,b21_state,b21_state_spec)
            b21_probe.ctrl[:]=d.ctrl[:]
            b21_probe.ctrl[aids]=b22_selected
            mujoco.mj_forward(m,b21_probe)
            b25_initial_pairs=set()
            for ci in range(d.ncon):
                c=d.contact[ci];g1,g2=int(c.geom1),int(c.geom2)
                if object_gid in (g1,g2):continue
                if (int(m.geom_bodyid[g1])==0)!=(int(m.geom_bodyid[g2])==0):
                    b25_initial_pairs.add(tuple(sorted((g1,g2))))
            b25_violation=None
            for sub in range(SUBSTEPS):
                mujoco.mj_step(m,b21_probe)
                b25_env_clearance_checks+=1
                for ci in range(b21_probe.ncon):
                    c=b21_probe.contact[ci];g1,g2=int(c.geom1),int(c.geom2)
                    if object_gid in (g1,g2):continue
                    if (int(m.geom_bodyid[g1])==0)!=(int(m.geom_bodyid[g2])==0):
                        if tuple(sorted((g1,g2))) not in b25_initial_pairs:
                            b25_violation={'step':b21_step,'substep':sub+1,
                                'reason':'NEW_ROBOT_ENV_CONTACT','geoms':[g1,g2]};break
                if b25_violation:break
            if b25_violation:
                if b25_first_unexpected_contact is None:
                    b25_first_unexpected_contact=b25_violation
                if b22_selected_alpha == -1.0 and b25_path_executed:
                    b25_path_rejected={'step':b21_step,'name':b25_path_executed[-1]['name'],
                        **b25_violation}
                    b25_path_executed.pop()
                    b25_path_index-=1
                    b25_path_failed=True
                b22_selected=b22_hold.copy();b22_selected_alpha=0.0
                print('B409_25_ENV_VETO:',json.dumps(b25_violation),flush=True)
        if b22_selected_alpha == 0.0:
            b25_steps_with_zero_alpha+=1
        if b22_selected is None:
            b21_hold_active=True
            b21_hold_q=b22_hold.copy()
            b22_selected=b22_hold.copy()
            b22_selected_alpha=None
        else:
            b21_hold_active=False
            b21_hold_q=None
        ctrl[:6]=b22_selected
        if 90<=b21_step<=120:
            b22_decisions.append({'step':b21_step,'alpha':b22_selected_alpha,
                'rejected':b22_rejection,'actual_q':b22_hold.tolist(),
                'desired_q':b22_desired.tolist(),'selected_q':b22_selected.tolist()})
    d.ctrl[aids] = ctrl
    b21_actual_max_force = 0.0
    b21_actual_contact_names = set()
    for b21_sub in range(SUBSTEPS):
        mujoco.mj_step(m, d)
        if 90 <= b21_step <= 120:
            for b21_ci in range(d.ncon):
                b21_c=d.contact[b21_ci]
                b21_g1,b21_g2=int(b21_c.geom1),int(b21_c.geom2)
                if object_gid not in (b21_g1,b21_g2):
                    continue
                b21_other=b21_g2 if b21_g1==object_gid else b21_g1
                if int(m.geom_bodyid[b21_other])==0:
                    continue
                b21_name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,b21_other) or str(b21_other)
                b21_force=np.zeros(6)
                mujoco.mj_contactForce(m,d,b21_ci,b21_force)
                b21_actual_max_force=max(b21_actual_max_force,float(np.linalg.norm(b21_force[:3])))
                b21_actual_contact_names.add(b21_name)
    if 90 <= b21_step <= 120:
        b21_pos=np.asarray(d.geom_xpos[object_gid],dtype=float)
        b21_preflight_events.append({'step':b21_step,
            'drift_from_step90_mm':float(np.linalg.norm(b21_pos-b21_object90)*1000),
            'hold_active':bool(b21_hold_active),
            'actual_object_contact_geoms':sorted(b21_actual_contact_names),
            'actual_max_contact_force_n':round(b21_actual_max_force,5)})

    actual = d.qpos[qids].copy()
    desired = d.ctrl[aids].copy()

    if not np.isfinite(actual).all():
        finite = False
        print("NONFINITE_STATE_AT:", step)
        break

    err_deg = np.rad2deg(actual - desired)
    tracking_errors.append(err_deg)

    object_xyz = d.geom_xpos[object_gid].copy()
    object_max_z = max(object_max_z, float(object_xyz[2]))

    fixed_xyz = d.geom_xpos[fixed_pad_gid].copy()
    moving_xyz = d.geom_xpos[moving_pad_gid].copy()

    jaw_gap = float(
        np.linalg.norm(fixed_xyz - moving_xyz) * 1000
    )

    contacts = []
    fixed_hit = False
    moving_hit = False
    nonpad_hit = False
    support_hit = False
    other_hit = False

    fixed_pad_force = 0.0
    moving_pad_force = 0.0

    # B386 diagnostic: complete contacts and actuator loads
    contact_pairs = []

    actuator_force = d.actuator_force[aids].copy()

    joint_dof_ids = np.array(
        [int(m.jnt_dofadr[j]) for j in jids],
        dtype=int,
    )

    joint_actuator_torque = d.qfrc_actuator[
        joint_dof_ids
    ].copy()

    joint_constraint_torque = d.qfrc_constraint[
        joint_dof_ids
    ].copy()

    force_limited = [
        bool(m.actuator_forcelimited[int(a)])
        for a in aids
    ]

    force_ranges = [
        m.actuator_forcerange[int(a)].tolist()
        for a in aids
    ]

    force_limit_ratio = []

    for i, aid in enumerate(aids):
        limit = max(abs(force_ranges[i][0]),
                    abs(force_ranges[i][1]))

        if force_limited[i] and limit > 0:
            force_limit_ratio.append(
                float(abs(actuator_force[i]) / limit)
            )
        else:
            force_limit_ratio.append(None)

    object_body_id = int(m.geom_bodyid[object_gid])
    object_free_joint_id = int(m.body_jntadr[object_body_id])
    object_qposadr = int(m.jnt_qposadr[object_free_joint_id])

    object_quaternion = d.qpos[
        object_qposadr + 3:object_qposadr + 7
    ].copy()

    for ci in range(d.ncon):
        contact = d.contact[ci]

        gid1 = int(contact.geom1)
        gid2 = int(contact.geom2)

        name1 = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, gid1
            ) or f"geom_{gid1}"
        )

        name2 = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, gid2
            ) or f"geom_{gid2}"
        )

        contact_force = np.zeros(6)
        mujoco.mj_contactForce(m, d, ci, contact_force)

        contact_pairs.append({
            "geom1": name1,
            "geom2": name2,
            "distance_mm": round(
                float(contact.dist * 1000), 4
            ),
            "normal_force_N": round(
                abs(float(contact_force[0])), 4
            ),
            "contact_pos_xyz": np.asarray(
                contact.pos, dtype=float
            ).tolist(),
            "contact_normal_xyz": np.asarray(
                contact.frame, dtype=float
            ).reshape(3, 3)[0].tolist(),
            "contact_distance_mm": float(
                contact.dist * 1000.0
            ),
        })

    for k in range(d.ncon):
        c = d.contact[k]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        if g1 == object_gid:
            other = g2
        elif g2 == object_gid:
            other = g1
        else:
            continue

        body_id = int(m.geom_bodyid[other])

        body_name = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or f"body_{body_id}"
        )

        geom_name = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, other
            ) or f"geom_{other}"
        )

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, k, force)

        normal_force = abs(float(force[0]))
        max_force = max(max_force, normal_force)

        if other in b613_fixed_ids:
            fixed_hit = True
            fixed_pad_force = max(
                fixed_pad_force, normal_force
            )

        elif other in b613_moving_ids:
            moving_hit = True
            moving_pad_force = max(
                moving_pad_force, normal_force
            )

        elif body_id in jaw_bodies:
            nonpad_hit = True

        elif (
            body_name == "world"
            or any(
                token in (body_name + geom_name).lower()
                for token in ["floor", "table", "bin"]
            )
        ):
            support_hit = True

        else:
            other_hit = True

        contacts.append({
            "geom": geom_name,
            "body": body_name,
            "distance_mm": round(float(c.dist) * 1000, 4),
            "normal_force_N": round(normal_force, 4),
        })

    if fixed_hit:
        pad_frames["fixed"] += 1

    if moving_hit:
        pad_frames["moving"] += 1

    if fixed_hit and moving_hit:
        pad_frames["both"] += 1

    if fixed_hit or moving_hit:
        jaw_contact_frames += 1

    if nonpad_hit:
        nonpad_jaw_frames += 1

    if support_hit:
        support_contact_frames += 1

    if other_hit:
        other_contact_frames += 1


    b7_pairs=[]
    for b7_ci in range(d.ncon):
        b7_c=d.contact[b7_ci]
        if int(b7_c.geom1)==object_gid:
            b7_other=int(b7_c.geom2)
        elif int(b7_c.geom2)==object_gid:
            b7_other=int(b7_c.geom1)
        else:
            continue
        if b7_other not in b613_fixed_ids and b7_other not in b613_moving_ids:
            continue
        b7_f=np.zeros(6)
        mujoco.mj_contactForce(m,d,b7_ci,b7_f)
        b7_pairs.append({'contact':b7_c,'other':b7_other,
                         'force':abs(float(b7_f[0]))})
    b7_opposing_now=b7_valid_pair(b7_pairs,object_xyz,object_quaternion,
                                  b613_fixed_ids,b613_moving_ids,object_gid)
    b73_last_fixed_force=float(fixed_pad_force)
    b73_last_moving_force=float(moving_pad_force)
    if gripper_latched and b611_phase in ('HOLD','LIFT'):
        if not b7_opposing_now and b73_first_opposing_loss_step is None:
            b73_first_opposing_loss_step=step+1
        if not (fixed_hit and moving_hit) and b73_first_both_loss_step is None:
            b73_first_both_loss_step=step+1
    if b7_opposing_now:
        b7_pair_frames+=1
    if b7_stage=='CLOSE' and b7_opposing_now:
        b7_pair_streak+=1
    else:
        b7_pair_streak=0

    # B389.2: balanced bilateral force latch
    if not gripper_latched:

        min_force = min(
            float(fixed_pad_force),
            float(moving_pad_force),
        )

        max_pad_force = max(
            float(fixed_pad_force),
            float(moving_pad_force),
        )

        force_ratio = max_pad_force / max(min_force, 1e-9)

        balanced_now = (
            b7_stage == 'CLOSE'
            and b7_opposing_now
            and b7_pair_streak >= 2
            and fixed_hit and moving_hit
        )

        if balanced_now:
            balanced_contact_streak += 1
        else:
            balanced_contact_streak = 0

        if balanced_contact_streak >= STABLE_CONTACT_FRAMES:

            gripper_latched = True
            b7_stage='LATCHED'
            b7_latch_geometry_ok=True
            b7_closed_step=step+1
            gripper_latch_step = step + 1
            gripper_latch_target = (
            float(d.ctrl[aids[5]])
            - POST_LATCH_CLOSE_BIAS_RAD
        )

            R = d.xmat[fixed_body].reshape(3, 3)

            gripper_latch_anchor_local = (
                R.T @ (object_xyz - d.xpos[fixed_body])
            )

            gripper_latch_object_xyz = object_xyz.copy()

            b611_phase = "HOLD"
            b611_hold_frames = 0
            b611_loss_streak = 0
            b611_lift_reference = d.xpos[fixed_body].copy()
            b611_lift_start_object_z = float(object_xyz[2])
            b612_hold_q = d.qpos[qids[:5]].copy()


            R_obj_latch = quat_to_mat(object_quaternion)

            fixed_pad_anchor_object_local = (
                R_obj_latch.T @ (fixed_xyz - object_xyz)
            )

            moving_pad_anchor_object_local = (
                R_obj_latch.T @ (moving_xyz - object_xyz)
            )


            object_displacement_at_latch_mm = float(
                np.linalg.norm(object_xyz - object_start) * 1000
            )

            print(
                "B389.2 GRIPPER_LATCHED:",
                gripper_latch_step,
                "FIXED_FORCE_N:", fixed_pad_force,
                "MOVING_FORCE_N:", moving_pad_force,
                "FORCE_RATIO:", round(force_ratio, 3),
                "PRE_LATCH_DISPLACEMENT_MM:",
                round(object_displacement_at_latch_mm, 3),
            )

    # Measure object translation relative to gripper frame.
    relative_slip_mm = None

    if (
        gripper_latched
        and gripper_latch_anchor_local is not None
    ):
        R = d.xmat[fixed_body].reshape(3, 3)

        current_local = (
            R.T @ (object_xyz - d.xpos[fixed_body])
        )

        relative_slip_mm = float(
            np.linalg.norm(
                current_local - gripper_latch_anchor_local
            ) * 1000
        )

        max_relative_slip_mm = max(
            max_relative_slip_mm,
            relative_slip_mm,
        )


    fixed_pad_material_slip_mm = None
    moving_pad_material_slip_mm = None

    if (
        gripper_latched
        and fixed_pad_anchor_object_local is not None
        and moving_pad_anchor_object_local is not None
    ):
        R_obj_now = quat_to_mat(object_quaternion)

        fixed_now_local = (
            R_obj_now.T @ (fixed_xyz - object_xyz)
        )

        moving_now_local = (
            R_obj_now.T @ (moving_xyz - object_xyz)
        )

        fixed_pad_material_slip_mm = float(
            np.linalg.norm(
                fixed_now_local - fixed_pad_anchor_object_local
            ) * 1000
        )

        moving_pad_material_slip_mm = float(
            np.linalg.norm(
                moving_now_local - moving_pad_anchor_object_local
            ) * 1000
        )

        max_fixed_pad_material_slip_mm = max(
            max_fixed_pad_material_slip_mm,
            fixed_pad_material_slip_mm
        )

        max_moving_pad_material_slip_mm = max(
            max_moving_pad_material_slip_mm,
            moving_pad_material_slip_mm
        )


    if relative_slip_mm is not None:
        b73_last_slip=float(relative_slip_mm)

    # B409.6.11: verify contacts before and during lift.
    if gripper_latched:

        both_now = bool(fixed_hit and moving_hit)

        if not both_now:
            b611_loss_streak += 1
        else:
            b611_loss_streak = 0

        if (
            relative_slip_mm is not None
            and relative_slip_mm > B611_MAX_SLIP_MM
        ):
            b611_phase = "ABORT"
            if b611_abort_reason is None:
                b611_abort_reason = "SLIP_GT_5MM"

        if (
            (b611_phase == "LIFT" and b611_loss_streak >= 2)
            or
            (b611_phase == "HOLD" and b611_loss_streak >= 12)
        ):
            previous_phase = b611_phase
            b611_phase = "ABORT"
            if b611_abort_reason is None:
                b611_abort_reason = (
                    "LIFT_CONTACT_LOST_2_FRAMES"
                    if previous_phase == "LIFT"
                    else "HOLD_CONTACT_LOST_12_FRAMES"
                )

        if b611_phase == "HOLD":
            if both_now and b7_opposing_now:
                b611_hold_frames += 1
            else:
                b611_hold_frames = 0

            if (step+1-gripper_latch_step)>=30 and b611_hold_frames<B611_HOLD_FRAMES:
                b611_phase='ABORT'
                b611_abort_reason='GEOMETRIC_CONTACT_NOT_STABLE'
            if b611_phase=='HOLD' and b611_hold_frames >= B611_HOLD_FRAMES:
                b611_phase = "LIFT"
                b611_lift_reference = d.xpos[fixed_body].copy()
                b619_rot_ref = d.xmat[fixed_body].reshape(3, 3).copy()

        elif b611_phase == "LIFT":
            b611_lift_progress = min(
                B611_LIFT_HEIGHT_M,
                b611_lift_progress
                + B611_LIFT_SPEED_M_PER_FRAME,
            )

            b611_max_lift_progress = max(
                b611_max_lift_progress,
                b611_lift_progress,
            )

            if (
                b611_lift_start_object_z is not None
                and np.isfinite(object_xyz[2])
            ):
                rise = (
                    float(object_xyz[2])
                    - b611_lift_start_object_z
                ) * 1000.0

                b611_max_object_rise_mm = max(
                    b611_max_object_rise_mm,
                    rise,
                )

            if (
                b611_lift_progress >= B611_LIFT_HEIGHT_M
                and (
                    d.xpos[fixed_body][2]
                    >= b611_lift_reference[2]
                    + B611_LIFT_HEIGHT_M - 0.003
                )
            ):
                b611_phase = "COMPLETE"

    # B409.8: terminal physical completion gate; never changes an actuator command.
    # Requires 10 consecutive end-of-run frames of bilateral opposing contact,
    # actual object lift, no support contact, and bounded measured slip.
    if gripper_latched and b611_phase == "LIFT":
        b8_current_good = (
            bool(fixed_hit and moving_hit)
            and bool(b7_opposing_now)
            and not bool(support_hit)
            and relative_slip_mm is not None
            and np.isfinite(relative_slip_mm)
            and 0.0 <= float(relative_slip_mm) <= B611_MAX_SLIP_MM
        )
        b8_stable_tail = (b8_stable_tail + 1) if b8_current_good else 0
        b8_final_rise_mm = (
            1000.0 * (float(object_xyz[2]) - float(b611_lift_start_object_z))
            if b611_lift_start_object_z is not None and np.isfinite(object_xyz[2])
            else float("nan")
        )
        if (
            step + 1 == len(actions)
            and b8_stable_tail >= 10
            and b611_abort_reason is None
            and b611_lift_progress >= B611_LIFT_HEIGHT_M - 1e-6
            and np.isfinite(b8_final_rise_mm)
            and b8_final_rise_mm >= 50.0
            and max_relative_slip_mm <= B611_MAX_SLIP_MM
            and bool(b7_plan_ok)
            and bool(b7_latch_geometry_ok)
        ):
            b611_phase = "COMPLETE"
            b8_terminal_verified = True

    b611_phase_counts[b611_phase] = (
        b611_phase_counts.get(b611_phase, 0) + 1
    )

    records.append({
        "step": step + 1,
        "b619_orientation_error_deg": (
            float(np.rad2deg(np.arccos(np.clip(
                (
                    np.trace(
                        b619_rot_ref.T
                        @ d.xmat[fixed_body].reshape(3, 3)
                    ) - 1.0
                ) / 2.0,
                -1.0, 1.0,
            ))))
            if b619_rot_ref is not None else None
        ),

        "b7_stage": b7_stage,
        "b73_jaw_extra_close_rad": float(b73_hold_close_total),
        "b73_last_fixed_force_N": float(b73_last_fixed_force),
        "b73_last_moving_force_N": float(b73_last_moving_force),
        "b7_opposing_contact": bool(b7_opposing_now),
        "b7_opposing_pair_streak": int(b7_pair_streak),
        "b611_phase": b611_phase,
        "b611_abort_reason": b611_abort_reason,
        "b611_lift_progress_mm": b611_lift_progress * 1000,

        "object_xyz": object_xyz.tolist(),
        "jaw_gap_mm": jaw_gap,
        "fixed_pad_force_N": fixed_pad_force,
        "moving_pad_force_N": moving_pad_force,
        "gripper_latched": gripper_latched,
        "gripper_latch_target_rad": gripper_latch_target,
        "relative_slip_mm": relative_slip_mm,
        "fixed_pad_material_slip_mm": fixed_pad_material_slip_mm,
        "moving_pad_material_slip_mm": moving_pad_material_slip_mm,

        "fixed_pad_contact": fixed_hit,
        "moving_pad_contact": moving_hit,
        "nonpad_jaw_contact": nonpad_hit,
        "support_contact": support_hit,
        "other_contact": other_hit,
        "contacts": contacts,
        "actual_deg": np.rad2deg(actual).tolist(),
        "target_deg": np.rad2deg(desired).tolist(),
        "tracking_error_deg": err_deg.tolist(),

        "all_contact_pairs": contact_pairs,
        "b620_fixed_pad_xyz": fixed_xyz.tolist(),
        "b620_moving_pad_xyz": moving_xyz.tolist(),
        "b620_gripper_body_xyz": (
            d.xpos[fixed_body].copy().tolist()
        ),
        "actuator_force": actuator_force.tolist(),
        "joint_actuator_torque_nm": joint_actuator_torque.tolist(),
        "joint_constraint_torque_nm": joint_constraint_torque.tolist(),
        "actuator_force_limited": force_limited,
        "actuator_force_range": force_ranges,
        "actuator_force_limit_ratio": force_limit_ratio,
        "object_quaternion": object_quaternion.tolist(),

    })

# --------------------------------------------------
# 5. METRICS
# --------------------------------------------------

errors = np.asarray(tracking_errors)

if len(errors):
    error_stats = {
        "mean_abs_deg": np.mean(np.abs(errors), axis=0).tolist(),
        "p95_abs_deg": np.percentile(
            np.abs(errors), 95, axis=0
        ).tolist(),
        "max_abs_deg": np.max(
            np.abs(errors), axis=0
        ).tolist(),
    }
else:
    error_stats = {}

object_end = d.geom_xpos[object_gid].copy()

lift_mm = float(
    (object_max_z - start_z) * 1000
)

report = {
    "stage": "B390.3_pad_only_y_pos2mm",
    "mujoco_version": mujoco.__version__,
    "scene": str(SCENE),
    "scene_hash": scene_hash,
    "episode": 18,
    "frames_expected": len(actions),
    "frames_executed": len(records),
    "finite": finite,
    "object_initial_xml": object_initial_xml.tolist(),
    "object_position_offset_local_mm": OBJECT_OFFSET_LOCAL_MM.tolist(),
    "object_start": object_start.tolist(),
    "object_end": object_end.tolist(),
    "object_max_z": object_max_z,
    "object_lift_mm": lift_mm,
    "pad_contact_frames": pad_frames,
    "jaw_contact_frames": jaw_contact_frames,
    "nonpad_jaw_contact_frames": nonpad_jaw_frames,
    "support_contact_frames": support_contact_frames,
    "other_contact_frames": other_contact_frames,
    "max_normal_force_N": max_force,
    "tracking_error": error_stats,
    "records": records,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
    "gripper_latched": bool(gripper_latched),
    "gripper_latch_step": gripper_latch_step,
    "gripper_latch_target_rad": gripper_latch_target,
    "max_relative_slip_mm": float(max_relative_slip_mm),
    "max_fixed_pad_material_slip_mm": max_fixed_pad_material_slip_mm,
    "max_moving_pad_material_slip_mm": max_moving_pad_material_slip_mm,

    "post_latch_close_bias_rad": POST_LATCH_CLOSE_BIAS_RAD,
    "min_pad_force_N": MIN_PAD_FORCE_N,
    "max_pad_force_ratio": MAX_PAD_FORCE_RATIO,
    "stable_contact_frames_required": STABLE_CONTACT_FRAMES,
    "balanced_contact_streak": balanced_contact_streak,
    "object_displacement_at_latch_mm": object_displacement_at_latch_mm,

}

report["gripper_collision_mode"] = "pad_only"

report["stage"] = "B409.6.4_batch_replay"
report["physics_config"] = {
    "timestep": 0.0025,
    "iterations": 10,
    "solref": 0.01,
    "substeps": SUBSTEPS,
    "active_scale": 0.0,
}

report["disabled_nonpad_gripper_geoms"] = disabled_gripper_geom_names

report["b73_hold_close_steps"] = b73_hold_close_steps
report["b73_jaw_extra_close_rad"] = b73_hold_close_total
report["b73_close_block_reason"] = b73_close_block_reason
report["b73_first_opposing_loss_step"] = b73_first_opposing_loss_step
report["b73_first_both_loss_step"] = b73_first_both_loss_step
report["b7_version"] = "B409.7.3_CONTACT_MAINTENANCE"
report["b7_plan"] = b7_plan_best
report["b7_plan_candidates"] = b7_plan_candidates
report["b7_plan_ok"] = bool(b7_plan_ok)
report["b7_last_stage"] = b7_stage
report["b7_qualified_pair_frames"] = b7_pair_frames
report["b7_latch_geometry_ok"] = bool(b7_latch_geometry_ok)
report["b7_align_reached_step"] = b7_align_reached_step
report["b7_align_max_error_rad"] = b7_align_max_error_rad
report["b7_align_joint_error_deg"] = b7_align_joint_error_deg
report["b7_align_failure_joint"] = b7_align_failure_joint
report["b7_close_start_step"] = b7_close_start_step
report["b7_closed_step"] = b7_closed_step
report["b7_experiment_only"] = True
report["b8_terminal_verified"] = bool(b8_terminal_verified)
report["b8_final_stable_frames"] = int(b8_stable_tail)
report["b8_completion_rule"] = "FINAL_FRAME_10_STABLE_BOTH_OPPOSING_NO_SUPPORT_RISE50_SLIP5_LIFT60"
report["b611_phase"] = b611_phase
report["b611_abort_reason"] = b611_abort_reason
report["b611_phase_counts"] = b611_phase_counts
report["b611_lift_progress_mm"] = b611_lift_progress * 1000
report["b611_max_object_rise_mm"] = b611_max_object_rise_mm
report["b611_guarded_lift_verified"] = bool(
    bool(b7_plan_ok)
    and bool(b7_latch_geometry_ok)
    and b611_phase == "COMPLETE"
    and b611_abort_reason is None
    and b611_max_object_rise_mm >= 50.0
    and max_relative_slip_mm <= B611_MAX_SLIP_MM
)
report["b611_mode"] = "GUARDED_CONTACT_LIFT"
report["b611_source"] = "B409.6.4"
report["b611_hardware_enabled"] = False

report["b613_contact_model"] = "THREE_SPHERES_PER_JAW"
report["b613_xml_modified"] = False
report["b613_control_source"] = "B409.6.12 HOLD_FIXED"
report["b613_fixed_pad_names"] = [
    f"fixed_jaw_sph_tip{i}" for i in (1, 2, 3)
]
report["b613_moving_pad_names"] = [
    f"moving_jaw_sph_tip{i}" for i in (1, 2, 3)
]

report["b619_controller"] = "WEIGHTED_6D_DLS"
report["b619_rotation_weight"] = 0.06
report["b619_ablation"] = False

report["b620_mode"] = "CONTACT_GEOMETRY_DIAGNOSTIC"
report["b620_dynamics_modified"] = False
report["b620_xml_modified"] = False

report["b74_mode"] = "BOUNDED_JAW_FEEDBACK_HOLD_AND_LIFT"
report["b74_contact_physics_modified"] = False
report["b74_original_slip_gate_unchanged"] = True
report['b13_live_ik'] = True
report['b13_plan_history'] = b13_plan_history
report['b13_failure_reason'] = b13_failure_reason
report['b13_last_plan_status'] = b13_last_plan_status
report['b13_replan_count'] = b13_replans
report['b13_align_geometry'] = ({k:v for k,v in b13_align_geometry.items()
    if k not in ('target_fixed','object_R')} if b13_align_geometry else None)
report_path = OUT / "B409_15_EP18.json"
report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

loaded = json.loads(report_path.read_text(encoding="utf-8"))

assert loaded["frames_executed"] == len(records)

print("\n========== 5. DYNAMIC RESULTS ==========")
print("FRAMES:", len(records), "/", len(actions))
print("FINITE:", finite)

print("\nPAD CONTACT FRAMES:")
print(json.dumps(pad_frames, indent=2))

print("\nJAW CONTACT FRAMES:", jaw_contact_frames)
print("NONPAD JAW CONTACT:", nonpad_jaw_frames)
print("SUPPORT CONTACT:", support_contact_frames)
print("OTHER CONTACT:", other_contact_frames)

print("\nOBJECT START:", object_start.tolist())
print("OBJECT END:", object_end.tolist())
print("OBJECT MAX Z:", object_max_z)
print("OBJECT LIFT MM:", round(lift_mm, 3))

print("\nMAX NORMAL FORCE N:", round(max_force, 4))

print("\nTRACKING ERROR:")
print(json.dumps(error_stats, indent=2))

print("\n========== FINAL VERDICT ==========")
print("SCENE_HASH: PASS")
print("DATA: PASS")
print("DYNAMIC_REPLAY:", "PASS" if finite and len(records) == len(actions) else "INCOMPLETE")
print("BOTH_PAD_CONTACT_FRAMES:", pad_frames["both"])
print("OBJECT_LIFT_MM:", round(lift_mm, 3))
print("JSON_WRITE_READ: PASS")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", report_path)
print("GRIPPER_LATCHED:", gripper_latched)
print("GRIPPER_LATCH_STEP:", gripper_latch_step)
print("GRIPPER_LATCH_TARGET_RAD:", gripper_latch_target)
print("MAX_RELATIVE_SLIP_MM:", round(max_relative_slip_mm, 3))
print("B389_15_CONTACT_PATCH_SLIP_COMPLETE")

# B409.21 auxiliary safety preflight result; original report not modified.
b21_path = Path(r"/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B409_25/B409_22_GUARD_TRACE.json")
b21_path.write_text(json.dumps({'first_blocked':b21_first_blocked,
    'events':b21_preflight_events,'decisions':b22_decisions,'source':'B409_15_EP18',
    'simulation_only':True,'active_scale':0.0},indent=2))
print('B409_21_TRACE:',b21_path,flush=True)

# B409.24 scan-only audit result
Path('/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B409_25/B409_24_BEAM.json').write_text(json.dumps(b24_scan,indent=2))

# B409.25: full-episode integration status, separate audit JSON.
b25_evidence={
    'frozen_candidate_path':b25_path,
    'detour_started_step':b25_path_started_step,
    'detour_path_executed':b25_path_executed,
    'detour_steps_accepted':len(b25_path_executed),
    'detour_all_four_accepted':len(b25_path_executed)==4,
    'detour_rejected':b25_path_rejected,
    'detour_max_object_drift_preview_mm':b25_max_drift_mm,
    'first_new_robot_environment_contact_veto':b25_first_unexpected_contact,
    'physics_substep_preflight_checks':b25_total_guard_checks,
    'environment_substep_preflight_checks':b25_env_clearance_checks,
    'zero_alpha_control_frames':b25_steps_with_zero_alpha,
    'grasp_state_machine_phase':b611_phase,
    'grasp_latch_step':gripper_latch_step,
    'align_step':b7_align_reached_step,
    'abort_reason':b611_abort_reason,
    'note':'Detour substeps validated before use; completion requires physical evidence.'}
Path(r"/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco/B409_25/B409_25_DETOUR_EVIDENCE.json").write_text(
    json.dumps(b25_evidence,indent=2,ensure_ascii=False))
print('B409_25_DETOUR_EVIDENCE:',json.dumps(b25_evidence),flush=True)
