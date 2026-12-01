import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"
PHYSICS_SCHEDULE = (7, 7, 6)


ROOT = Path("outputs/b386_mujoco/b386_9_84")

SCENE = ROOT / "scene_v15_shifted_wall" / (
    "scene_b386_act70_visual_v15_shifted_wall_b386_70_supportfix.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b407_mujoco/b407_12/B407_43_3_5_156")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = os.environ["B386_EXPECTED_HASH"]

assert SCENE.is_file()
assert DATA.is_file()

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

sys.path.insert(0, str(Path("outputs/b379_mujoco").resolve()))
from b379_act_sim_adapter import act_to_mujoco

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

print("========== B386.72.5 DYNAMIC REPLAY ==========")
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

indices = np.flatnonzero(eps == 27)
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
print("EPISODE: 27")
print("FRAMES:", len(actions))
print("STATE:", states.shape)
print("ACTION:", actions.shape)

# --------------------------------------------------
# 2. LOAD B386.70 CANDIDATE MODEL
# --------------------------------------------------

m = mujoco.MjModel.from_xml_path(str(SCENE))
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
# 3. INITIALIZE ROBOT AND OBJECT
# --------------------------------------------------


# ============================================================
# B407.43.3.5.36
# HISTORICAL B390.3 PAD-ONLY COLLISION
# ============================================================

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

pad_before = {
    gid: (
        int(m.geom_contype[gid]),
        int(m.geom_conaffinity[gid]),
    )
    for gid in pad_ids
}

assert all(
    a != 0 and b != 0
    for a, b in pad_before.values()
), "PAD_COLLISION_NOT_ENABLED"

disabled_nonpad_geoms = []

for gid in range(m.ngeom):

    body_id = int(m.geom_bodyid[gid])

    if body_id not in pad_body_ids:
        continue

    if gid in pad_ids:
        continue

    name = (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid,
        )
        or str(gid)
    )

    m.geom_contype[gid] = 0
    m.geom_conaffinity[gid] = 0

    disabled_nonpad_geoms.append(name)

for gid in pad_ids:
    assert (
        int(m.geom_contype[gid]),
        int(m.geom_conaffinity[gid]),
    ) == pad_before[gid]

assert disabled_nonpad_geoms, "NO_NONPAD_GEOMS_FOUND"

print()
print("========== B407.43.3.5.36 PAD ONLY ==========")
print("FIXED PAD:", fixed_pad_gid)
print("MOVING PAD:", moving_pad_gid)
print("DISABLED NONPAD GEOMS:", disabled_nonpad_geoms)
print("PAD COLLISION: PRESERVED")
print("OTHER GEOM COLLISION MASKS: UNCHANGED")
print("XML MODIFIED: NO")
print("================================================")



# B407.87: Restore collision flags from the unmodified source XML.
# Preserve the XML's intentionally disabled collision geometries.
from pathlib import Path as _Path87
import json as _json87
import hashlib as _hash87

_b40787_report = _json87.loads(
    _Path87(
        "outputs/b407_mujoco/b407_12/"
        "B407_43_3_5_59/b407_59_dynamic_lift20.json"
    ).read_text()
)

_b40787_scene = _Path87(_b40787_report["scene"])

assert _hash87.sha256(
    _b40787_scene.read_bytes()
).hexdigest() == _b40787_report["scene_hash"]

_b40787_original = mujoco.MjModel.from_xml_path(
    str(_b40787_scene.resolve())
)

assert m.ngeom == _b40787_original.ngeom

for _g87 in range(m.ngeom):
    assert int(m.geom_type[_g87]) == int(
        _b40787_original.geom_type[_g87]
    )

    assert int(m.geom_bodyid[_g87]) == int(
        _b40787_original.geom_bodyid[_g87]
    )

    m.geom_contype[_g87] = (
        _b40787_original.geom_contype[_g87]
    )

    m.geom_conaffinity[_g87] = (
        _b40787_original.geom_conaffinity[_g87]
    )

for _name87 in ("camera_box2", "b386_visual_bin1_far"):
    _gid87 = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, _name87
    )
    assert _gid87 >= 0
    assert int(m.geom_contype[_gid87]) == 1
    assert int(m.geom_conaffinity[_gid87]) == 1

print("B40787_ORIGINAL_COLLISION_RESTORED: PASS", flush=True)
print("B40787_CAMERA_AND_WALL_COLLISION: ENABLED", flush=True)

mujoco.mj_resetData(m, d)

# ACT observation state -> MuJoCo control coordinates.
q0 = np.asarray(act_to_mujoco(states[0], m), dtype=float)

assert q0.shape == (6,)
assert np.isfinite(q0).all()

d.qpos[qids] = q0
d.qvel[:] = 0
d.ctrl[aids] = q0

# Preserve object position from candidate scene.
mujoco.mj_forward(m, d)

object_initial_xml = d.qpos[6:13].copy()

# Let the robot and object settle.
for _ in range(100):
    mujoco.mj_step(m, d)

object_start = d.geom_xpos[object_gid].copy()
start_z = float(object_start[2])

print("\n========== 3. INITIAL POSE ==========")
print("ROBOT_Q0:", q0.tolist())
print("OBJECT_XML_QPOS:", object_initial_xml.tolist())
print("OBJECT_SETTLED:", object_start.tolist())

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


def shoulder_pan_offset(frame):
    if frame < 64:
        return 0.0
    if frame <= 73:
        return -2.0 * (frame - 63) / 10
    if frame <= 186:
        return -2.0
    if frame <= 188:
        return -2.0 - 2.0 * (frame - 186) / 2
    if frame <= 233:
        return -4.0
    if frame <= 243:
        return -4.0 * (243 - frame) / 10
    return 0.0


_b407_hold_target = None

_b407_pose_hold = None


# B407.59: simulation-only dynamic Cartesian lift.
_b40759_start = None
_b40759_scratch = mujoco.MjData(m)
_b40759_vids = [
    int(m.jnt_dofadr[j]) for j in jids[:5]
]

# B407.149: append simulation-only transport control frames.
actions = np.concatenate([actions, np.repeat(actions[-1:], 200, axis=0)],axis=0)
# B407.152: retain original 559 frames, append 80 micro-alignment frames.
actions = np.concatenate((actions, np.repeat(actions[-1:], 80, axis=0)), axis=0)
# B407.154: append 6 gradual 40-frame descent stages from B407.153 preflight.
actions = np.concatenate((actions, np.repeat(actions[-1:], 240, axis=0)), axis=0)
_b155_baseline_nonpad={'fixed_jaw_sph_tip1': 1.2674, 'fixed_jaw_sph_tip2': 1.2205, 'fixed_jaw_box3': 0.7443, 'fixed_jaw_box4': 0.644, 'moving_jaw_sph_tip1': 1.6622, 'moving_jaw_sph_tip2': 2.4444, 'geom_53': 0.3732}
# B407.156: release only after the original 879 verified frames.
actions=np.concatenate((actions,np.repeat(actions[-1:],220,axis=0)),axis=0)
for step, action in enumerate(actions):

    ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert ctrl.shape == (6,)
    assert np.isfinite(ctrl).all()

    # B407.43.3.5.34:
    # No shoulder_pan offset.

    # B407.127 SIMULATION-ONLY TOP-ENTRY CONTROL, no hardware.
    # Frame 70 is the last unmodified approach frame.
    if 70 <= step < 175:
        _frame127 = step + 1
        _goal127 = np.asarray([-0.5868976253631732, 0.7294177650052179, -1.0860229866835371, 1.7248679867912502, 0.9422077361043061], dtype=float)
        if _frame127 <= 140:
            _u127 = float(np.clip((_frame127 - 70)/(140-70), 0.0, 1.0))
            _u127 = _u127**3*(10.0-15.0*_u127+6.0*_u127**2)
            _q70_127 = np.asarray([-0.620504002619504, 0.31712746413625126, -0.4148818416109612, 1.4938291446856897, 0.11815174852126051], dtype=float)
            ctrl[:5] = (1-_u127)*_q70_127 + _u127*_goal127
        else:
            ctrl[:5] = _goal127
        for _i127, _j127 in enumerate(jids[:5]):
            if m.jnt_limited[_j127]:
                _low127, _high127 = m.jnt_range[_j127]
                assert _low127 <= ctrl[_i127] <= _high127, ("JOINT_LIMIT",step,_i127)
        assert np.isfinite(ctrl).all()

    # B407.40: simulation-only gripper release timing test.
    # step 174 corresponds to recorded frame 175.
    if step == 174:
        _b407_hold_target = float(ctrl[5])
        print(
            "B40740_HOLD_TARGET_RAD:",
            _b407_hold_target,
            flush=True,
        )

    # Hold gripper target during recorded frames 176-220.
    if 175 <= step < 220:
        assert _b407_hold_target is not None
        ctrl[5] = _b407_hold_target


    # B407.54: preserve ACT pose during frames 176-220.
    if step == 174:
        _b407_pose_hold = ctrl[:5].copy()
        print("B40754_POSE_CAPTURED", flush=True)

    if 175 <= step < 220:
        assert _b407_pose_hold is not None
        ctrl[:5] = _b407_pose_hold


    # B407.59: 20mm lift over 20 control frames.
    # Preserve the existing gripper-hold command.
    if 175 <= step < 220:
        if _b40759_start is None:
            mujoco.mj_forward(m, d)
            _b40759_start = (
                d.geom_xpos[fixed_pad_gid].copy()
                + d.geom_xpos[moving_pad_gid].copy()
            ) / 2
            print("B40759_LIFT_START:", _b40759_start, flush=True)

        _b40759_scratch.qpos[:] = d.qpos
        _b40759_scratch.qvel[:] = 0

        _target = _b40759_start.copy()
        _target[2] += 0.001 * min(step - 174, 20)

        for _iteration in range(60):
            mujoco.mj_forward(m, _b40759_scratch)

            _current = (
                _b40759_scratch.geom_xpos[fixed_pad_gid]
                + _b40759_scratch.geom_xpos[moving_pad_gid]
            ) / 2

            _error = _target - _current

            if np.linalg.norm(_error) < 0.0005:
                break

            _j1 = np.zeros((3, m.nv))
            _j2 = np.zeros((3, m.nv))
            _r1 = np.zeros((3, m.nv))
            _r2 = np.zeros((3, m.nv))

            mujoco.mj_jacGeom(
                m, _b40759_scratch, _j1, _r1, fixed_pad_gid
            )
            mujoco.mj_jacGeom(
                m, _b40759_scratch, _j2, _r2, moving_pad_gid
            )

            _J = ((_j1 + _j2) / 2)[:, _b40759_vids]

            _dq = _J.T @ np.linalg.solve(
                _J @ _J.T + 1e-4 * np.eye(3),
                _error,
            )
            _dq = np.clip(_dq, -0.025, 0.025)

            for _i in range(5):
                _jid = jids[_i]
                _qid = qids[_i]
                _value = _b40759_scratch.qpos[_qid] + _dq[_i]

                if m.jnt_limited[_jid]:
                    _lo, _hi = m.jnt_range[_jid]
                    _value = np.clip(_value, _lo, _hi)

                _b40759_scratch.qpos[_qid] = _value

        mujoco.mj_forward(m, _b40759_scratch)

        ctrl[:5] = _b40759_scratch.qpos[qids[:5]]

        if step in (175, 184, 194, 209, 219):
            _actual_error_mm = 1000 * np.linalg.norm(
                _target - (
                    _b40759_scratch.geom_xpos[fixed_pad_gid]
                    + _b40759_scratch.geom_xpos[moving_pad_gid]
                ) / 2
            )
            print(
                "B40759_IK",
                "STEP=", step,
                "TARGET_LIFT_MM=", min(step - 174, 20),
                "IK_ERROR_MM=", round(float(_actual_error_mm), 4),
                flush=True,
            )

    # B407.139: MuJoCo-only controlled transport lift; original frame 1..220 retained.
    if step == 219:
        _b407139_hold = ctrl.copy()
        _b407139_start_objz = float(d.geom_xpos[object_gid][2])
        _b407139_guard_consecutive_loss = 0
        _b407139_stop_reason = None
        _b407139_target = np.asarray([-0.5654459586732318, 0.09935815293367938, -0.9550429493828854, 1.728451342899999, 0.9548232503429898], dtype=float)
        _b407139_mid = np.asarray([-0.5870739570323799, 0.48614558064682734, -1.065861055019874, 1.728451394528769, 0.9432544675940754], dtype=float)
        for _k139, _j139 in enumerate(jids[:5]):
            if m.jnt_limited[_j139]:
                _b407139_target[_k139] = np.clip(_b407139_target[_k139], *m.jnt_range[_j139])
                _b407139_mid[_k139] = np.clip(_b407139_mid[_k139], *m.jnt_range[_j139])
    if step >= 220:
        ctrl[:] = _b407139_hold
    if step >= 260:
        _u139 = float(np.clip((step - 260) / 99.0, 0.0, 1.0))
        _w139 = _u139**3*(10.0 - 15.0*_u139 + 6.0*_u139**2)
        _q139 = (1.0 - _w139) * _b407139_hold[:5] + _w139 * _b407139_target
        ctrl[:5] = _q139
        ctrl[5] = _b407139_hold[5]
    assert np.isfinite(ctrl).all()
    if step == 359:
        _b407149_qs = [d.qpos[qids[:5]].copy()] + [np.array(x,dtype=float) for x in [[-0.42888380646119484, -0.07640485583042636, -0.7464953508310426, 1.715249823881787, 1.0589017434342793], [-0.2726848194882656, -0.1858273642283166, -0.637001710550986, 1.7237400933301819, 1.1796525438847416], [-0.10132617258618233, -0.247574949906108, -0.5800379344335505, 1.7284513419996952, 1.3120141280186854], [0.07659452421136304, -0.2567371888391215, -0.5745311123720658, 1.7284513419983814, 1.4511486837813505]]]
        _b407149_refpos = None
        _b407149_refrot = None
        _b407149_consecutive_loss = 0
    # B407.149: begin horizontal transport after B407.142 frame 359.
    if 359 <= step < 559:
        _t149 = step - 359
        _seg149 = min(_t149 // 50, 3)
        _u149 = float((_t149 % 50 + 1)/50.0)
        _w149 = _u149**3*(10.0-15.0*_u149+6.0*_u149**2)
        _qa149 = _b407149_qs[_seg149]
        _qb149 = _b407149_qs[_seg149+1]
        ctrl[:5] = (1.0-_w149)*_qa149+_w149*_qb149
        ctrl[5] = _b407139_hold[5]
    assert np.isfinite(ctrl).all()
    # B407.152: beginning only at frame 560, move +X via independently preflighted q target.
    if step == 559:
        _b152_start = d.qpos[qids[:5]].copy()
        _b152_goal = np.asarray([0.0725447881705017, -0.15342065533162483, -0.6795138876774096, 1.7284513419999996, 1.4479303436914848],dtype=float)
        _b152_gripper = _b407139_hold[5]
        _b152_ref_pos = None
        _b152_ref_rot = None
        _b152_loss = 0
        print('B152_START_Q_DEG', np.rad2deg(_b152_start).round(4).tolist(),flush=True)
    if 559 <= step < 639:
        _u152 = float(np.clip((step-559+1)/80.,0.,1.))
        _w152 = _u152**3*(10.-15.*_u152+6.*_u152**2)
        ctrl[:5] = (1.-_w152)*_b152_start+_w152*_b152_goal
        ctrl[5] = _b152_gripper
    assert np.isfinite(ctrl).all()
    # B407.154: descent follows the independently preflighted joint-space waypoints.
    if step == 639:
        _b154_qs=[d.qpos[qids[:5]].copy()]+[np.asarray(q,dtype=float) for q in [[0.07254519762252913, -0.3201167053726255, -0.3047428366425881, 1.521377391695897, 1.4479452394411876], [0.07254515569979594, -0.42562829656190615, -0.035624606248354035, 1.3576746208998915, 1.4479406413427955], [0.07254513934984357, -0.4984736094545462, 0.18518149229655975, 1.2096760563949942, 1.4479388220437157], [0.07254513061827435, -0.5462409229795671, 0.37551641095827765, 1.0670879255578474, 1.4479378084489636], [0.0725451253068638, -0.5702868089010455, 0.5428051672678869, 0.9238319382970304, 1.447937127334926], [0.07254512209546747, -0.5687738827107129, 0.6900052782097613, 0.7751097999738832, 1.4479366141806829]]]
        _b154_pad=d.geom_xpos[fixed_pad_gid].copy()
        _b154_Rpad=d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _b154_obj=d.geom_xpos[object_gid].copy()
        _b154_Robj=d.geom_xmat[object_gid].reshape(3,3).copy()
        _b154_local_ref=_b154_Rpad.T@(_b154_obj-_b154_pad)
        _b154_localrot_ref=_b154_Rpad.T@_b154_Robj
        _b154_loss=0
        _b154_stop_reason=None
        print('B154_START_Q_DEG',np.rad2deg(_b154_qs[0]).round(4).tolist(),flush=True)
    if 639 <= step < 879:
        _seg154=min((step-639)//40,5)
        _u154=float(((step-639)%40+1)/40)
        _w154=_u154**3*(10.-15.*_u154+6.*_u154*_u154)
        ctrl[:5]=(1.-_w154)*_b154_qs[_seg154]+_w154*_b154_qs[_seg154+1]
        ctrl[5]=_b407139_hold[5]
    assert np.isfinite(ctrl).all()
    if step == 879:
        _b156_arm=d.qpos[qids[:5]].copy()
        _b156_hold_grip=float(d.qpos[qids[5]])
        _b156_open=float(1.7453292)
        _b156_start_pos=d.geom_xpos[object_gid].copy()
        print('B156_RELEASE_START',880,'GRIP_RAD',_b156_hold_grip,'OPEN_TARGET',_b156_open,flush=True)
    if step >= 879:
        ctrl[:5]=_b156_arm
        _t156=step-879
        _u156=float(np.clip((_t156+1)/60.,0.,1.))
        _smooth156=_u156**3*(10.-15.*_u156+6.*_u156*_u156)
        ctrl[5]=(1.-_smooth156)*_b156_hold_grip+_smooth156*_b156_open
    assert np.isfinite(ctrl).all()
    d.ctrl[aids] = ctrl

    physics_steps = PHYSICS_SCHEDULE[step % 3]

    for _ in range(physics_steps):
        mujoco.mj_step(m, d)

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

        if other == fixed_pad_gid:
            fixed_hit = True

        elif other == moving_pad_gid:
            moving_hit = True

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

    records.append({
        "step": step + 1,
        "object_xyz": object_xyz.tolist(),
        "jaw_gap_mm": jaw_gap,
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
        "actuator_force": actuator_force.tolist(),
        "joint_actuator_torque_nm": joint_actuator_torque.tolist(),
        "joint_constraint_torque_nm": joint_constraint_torque.tolist(),
        "actuator_force_limited": force_limited,
        "actuator_force_range": force_ranges,
        "actuator_force_limit_ratio": force_limit_ratio,
        "object_quaternion": object_quaternion.tolist(),

    })
    if step >= 879:
        _R156=d.geom_xmat[object_gid].reshape(3,3).copy()
        _p156=d.geom_xpos[object_gid].copy()
        _half156=np.abs(_R156)@m.geom_size[object_gid,:3]
        _mn156,_mx156=_p156-_half156,_p156+_half156
        _clear156=[(_mn156[0]-0.228)*1000.,(0.412-_mx156[0])*1000.,
                   (_mn156[1]--0.077)*1000.,(0.077-_mx156[1])*1000.]
        _wall156=_floor156=_env156=0.
        _support156=False
        for _c156 in contact_pairs:
            _a156,_b156=str(_c156.get('geom1','')),str(_c156.get('geom2',''))
            _other156=_b156 if _a156=='b386_object_geom' else _a156
            _obj156='b386_object_geom' in (_a156,_b156)
            _pen156=max(0.,-float(_c156.get('distance_mm',0.)))
            if _obj156 and _other156=='b386_visual_bin1_floor':
                _floor156=max(_floor156,_pen156)
                _support156=True
            elif _a156.startswith('b386_visual_bin') or _b156.startswith('b386_visual_bin'):
                _wall156=max(_wall156,_pen156)
            elif not _obj156:
                _env156=max(_env156,_pen156)
        if (step+1)%20==0 or step==879:
            print('B156_PROGRESS','FRAME',step+1,'OBJECT_XYZ',_p156.round(6).tolist(),
                  'BOTTOM_MM',round(float(_mn156[2]*1000.),3),
                  'MIN_XY_CLEAR_MM',round(float(min(_clear156)),3),
                  'BOTH_PADS',bool(fixed_hit and moving_hit),
                  'FLOOR_CONTACT',_support156,'FLOOR_PEN_MM',round(_floor156,4),
                  'WALL_PEN_MM',round(_wall156,4),'OTHER_ENV_MM',round(_env156,4),flush=True)
        _reason156=None
        if not np.isfinite(_p156).all(): _reason156='NONFINITE_OBJECT_POSITION'
        elif min(_clear156)<-0.1: _reason156='OBJECT_OUTSIDE_BIN1_XY'
        elif _wall156>.1: _reason156='BIN_WALL_PEN_GT_0_1MM'
        elif _env156>.1: _reason156='OTHER_ENV_PEN_GT_0_1MM'
        elif _floor156>1.: _reason156='BIN1_FLOOR_PEN_GT_1MM'
        elif _mn156[2]<-.002: _reason156='OBJECT_BELOW_WORLD_Z_MINUS_2MM'
        if _reason156:
            print('B156_GUARD_STOP',step+1,_reason156,flush=True)
            break

    if 639 <= step < 879:
        _p154=d.geom_xpos[fixed_pad_gid].copy()
        _r154=d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _o154=d.geom_xpos[object_gid].copy()
        _O154=d.geom_xmat[object_gid].reshape(3,3).copy()
        _local154=_r154.T@(_o154-_p154)
        _localR154=_r154.T@_O154
        _slip154=float(np.linalg.norm(_local154-_b154_local_ref)*1000.)
        _rot154=float(np.degrees(Rotation.from_matrix(_b154_localrot_ref.T@_localR154).magnitude()))
        _half154=np.abs(_O154)@m.geom_size[object_gid,:3]
        _min154=_o154-_half154; _max154=_o154+_half154
        _bottom154=float(_min154[2]*1000.)
        _clear154=[(_min154[0]-0.228)*1000.,(0.412-_max154[0])*1000.,
                  (_min154[1]--0.077)*1000.,(0.077-_max154[1])*1000.]
        _bin154=_env154=_floor154=_nonpad154=0.
        _newgrown154=0.
        _newgrown_name154=None
        for _c154 in contact_pairs:
            _a154,_b154=str(_c154.get('geom1','')),str(_c154.get('geom2',''))
            _pen154=max(0.,-float(_c154.get('distance_mm',0.)))
            _obj154='b386_object_geom' in (_a154,_b154)
            _other154=_b154 if _a154=='b386_object_geom' else _a154
            _pads154=('fixed_jaw_sph_tip3','moving_jaw_sph_tip3')
            if _obj154 and _other154=='b386_visual_bin1_floor':
                _floor154=max(_floor154,_pen154)
            elif _a154.startswith('b386_visual_bin') or _b154.startswith('b386_visual_bin'):
                _bin154=max(_bin154,_pen154)
            elif _obj154 and _other154 not in _pads154:
                _nonpad154=max(_nonpad154,_pen154)
                _growth154=_pen154-_b155_baseline_nonpad.get(_other154,0.)
                if _growth154>_newgrown154:
                    _newgrown154=_growth154
                    _newgrown_name154=_other154
            elif not _obj154:
                _env154=max(_env154,_pen154)
        _b154_loss=0 if (fixed_hit and moving_hit) else _b154_loss+1
        if (step+1)%10==0 or step==639:
            print('B154_PROGRESS',step+1,'Z_MM',round(float(_o154[2]*1000),2),
                  'BOTTOM_MM',round(_bottom154,3),
                  'MIN_XY_CLEAR_MM',round(float(min(_clear154)),3),
                  'BOTH',bool(fixed_hit and moving_hit),
                  'BIN_MM',round(_bin154,4),'FLOOR_MM',round(_floor154,4),
                  'ENV_MM',round(_env154,4),'NONPAD_MM',round(_nonpad154,4),
                  'SLIP_MM',round(_slip154,3),'ROT_DEG',round(_rot154,3),flush=True)
        _stop154=None
        if _bin154>.1: _stop154='BIN_PEN_GT_0_1MM'
        elif _floor154>.1: _stop154='FLOOR_PEN_GT_0_1MM'
        elif _env154>.1: _stop154='OTHER_ENV_PEN_GT_0_1MM'
        elif _newgrown154>.1: _stop154='NEW_OR_GROWN_NONPAD_GT_0_1MM:'+str(_newgrown_name154)
        elif min(_clear154)<0: _stop154='OBJECT_OUTSIDE_BIN1_XY'
        elif _bottom154<0: _stop154='OBJECT_BELOW_WORLD_Z_ZERO'
        elif _b154_loss>=2: _stop154='BOTH_LOST_2_FRAMES'
        elif _slip154>5.: _stop154='LOCAL_SLIP_GT_5MM'
        elif _rot154>10.: _stop154='LOCAL_ROT_GT_10DEG'
        if _stop154:
            _b154_stop_reason=_stop154
            print('B154_GUARD_STOP',step+1,_stop154,flush=True)
            break

    if 559 <= step < 639:
        _p152 = d.geom_xpos[fixed_pad_gid].copy()
        _o152 = d.geom_xpos[object_gid].copy()
        _r152 = d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _R152 = d.geom_xmat[object_gid].reshape(3,3).copy()
        _local152 = _r152.T@(_o152-_p152)
        _localR152 = _r152.T@_R152
        if _b152_ref_pos is None:
            _b152_ref_pos = _local152.copy()
            _b152_ref_rot = _localR152.copy()
        _slip152 = float(np.linalg.norm(_local152-_b152_ref_pos)*1000.)
        _rot152 = float(np.degrees(Rotation.from_matrix(_b152_ref_rot.T@_localR152).magnitude()))
        _half152 = np.abs(_R152)@m.geom_size[object_gid,:3]
        _omin152,_omax152=_o152-_half152,_o152+_half152
        _bottom152 = float(_omin152[2]*1000.)
        _bin152 = 0.
        _other152 = 0.
        for _contact152 in contact_pairs:
            _a152 = str(_contact152.get('geom1',''))
            _b152 = str(_contact152.get('geom2',''))
            _pen152 = max(0.,-float(_contact152.get('distance_mm',0)))
            if _a152.startswith('b386_visual_bin') or _b152.startswith('b386_visual_bin'):
                _bin152=max(_bin152,_pen152)
            elif 'b386_object_geom' not in (_a152,_b152):
                _other152=max(_other152,_pen152)
        _b152_loss = 0 if (fixed_hit and moving_hit) else _b152_loss+1
        if (step+1)%10==0 or step==559:
            print('B152_PROGRESS',step+1,'OBJ_X',round(float(_o152[0]),5),
                  'BOTTOM_MM',round(_bottom152,3),'BOTH',bool(fixed_hit and moving_hit),
                  'BIN_MM',round(_bin152,4),'OTHER_ENV_MM',round(_other152,4),
                  'SLIP_MM',round(_slip152,3),'ROT_DEG',round(_rot152,3),flush=True)
        _reason152 = None
        if _bin152 > .1: _reason152 = 'BIN_PEN_GT_0_1MM'
        elif _other152 > .1: _reason152 = 'OTHER_ENV_PEN_GT_0_1MM'
        elif _bottom152 < 128.: _reason152 = 'OBJECT_BOTTOM_LT_128MM'
        elif _b152_loss >= 2: _reason152 = 'BOTH_LOST_2_FRAMES'
        elif _slip152 > 5.: _reason152 = 'SLIP_GT_5MM'
        elif _rot152 > 10.: _reason152 = 'REL_ROT_GT_10DEG'
        if _reason152 is not None:
            print('B152_GUARD_STOP',step+1,_reason152,flush=True)
            break

    if 359 <= step < 559:
        _f149 = d.geom_xpos[fixed_pad_gid].copy()
        _o149 = d.geom_xpos[object_gid].copy()
        _R149 = d.geom_xmat[fixed_pad_gid].reshape(3,3).copy()
        _O149 = d.geom_xmat[object_gid].reshape(3,3).copy()
        _relative_pos149 = _R149.T@(_o149-_f149)
        _relative_rot149 = _R149.T@_O149
        if _b407149_refpos is None:
            _b407149_refpos = _relative_pos149.copy()
            _b407149_refrot = _relative_rot149.copy()
        _slip149 = float(np.linalg.norm(_relative_pos149-_b407149_refpos)*1000.)
        _rot149 = float(np.degrees(Rotation.from_matrix(_b407149_refrot.T@_relative_rot149).magnitude()))
        _ext149 = (np.abs(_O149)@m.geom_size[object_gid,:3])[2]
        _bottom149 = float((_o149[2]-_ext149)*1000)
        _wall149=0.
        for _c149 in contact_pairs:
            _a149,_b149=str(_c149.get('geom1','')),str(_c149.get('geom2',''))
            if _a149.startswith('b386_visual_bin') or _b149.startswith('b386_visual_bin'):
                _wall149=max(_wall149,max(0.,-float(_c149.get('distance_mm',0.))))
        _b407149_consecutive_loss = 0 if fixed_hit and moving_hit else _b407149_consecutive_loss+1
        if (step+1)%25 == 0 or step == 359:
            print('B149_PROGRESS',step+1,'OBJECT_Y',round(float(_o149[1]),5),
                'BOTTOM_MM',round(_bottom149,3),'WALL_MM',round(_wall149,4),
                'BOTH',bool(fixed_hit and moving_hit),'SLIP_MM',round(_slip149,3),
                'REL_ROT_DEG',round(_rot149,3),flush=True)
        _stop149 = None
        if _wall149 > .1: _stop149 = 'BIN_GT_0_1MM'
        elif _bottom149 < 128.: _stop149='OBJECT_BOTTOM_LT_128MM'
        elif _b407149_consecutive_loss >= 2: _stop149='BOTH_CONTACT_LOSS_2_FRAMES'
        elif _slip149 > 5.: _stop149='LOCAL_SLIP_GT_5MM'
        elif _rot149 > 10.: _stop149='LOCAL_ROT_GT_10DEG'
        if _stop149:
            print('B149_GUARD_STOP',step+1,_stop149,flush=True)
            break

    # B407.139 guard: abort this SIMULATION run on unacceptable collision or lost hold.
    if step >= 260:
        _b139_max_bin = 0.0
        for _b139_contact in contact_pairs:
            _a139 = str(_b139_contact.get("geom1", ""))
            _b139 = str(_b139_contact.get("geom2", ""))
            if _a139.startswith("b386_visual_bin") or _b139.startswith("b386_visual_bin"):
                _b139_max_bin = max(_b139_max_bin, max(0.0, -float(_b139_contact.get("distance_mm",0))))
        if fixed_hit and moving_hit:
            _b407139_guard_consecutive_loss = 0
        else:
            _b407139_guard_consecutive_loss += 1
        _b139_dz = float(object_xyz[2] - _b407139_start_objz)
        if _b139_max_bin > 0.5:
            _b407139_stop_reason = "BIN_PENETRATION_GT_0_5MM"
        elif _b407139_guard_consecutive_loss >= 3:
            _b407139_stop_reason = "BOTH_PAD_LOSS_3_FRAMES"
        elif _b139_dz < -0.005:
            _b407139_stop_reason = "OBJECT_DROP_GT_5MM_FROM_FRAME220"
        if _b407139_stop_reason:
            print("B407139_EARLY_STOP", step+1, _b407139_stop_reason, flush=True)
            break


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
    "stage": "B386.72.5",
    "mujoco_version": mujoco.__version__,
    "scene": str(SCENE),
    "scene_hash": scene_hash,
    "episode": 27,
    "frames_expected": len(actions),
    "frames_executed": len(records),
    "finite": finite,
    "object_initial_xml": object_initial_xml.tolist(),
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
}

report_path = OUT / "b407_156_RELEASE.json"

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
print("B386_72_5_COMPLETE")
