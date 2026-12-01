import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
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

OUT = Path("outputs/b407_mujoco/b407_12/B407_43_3_5_101")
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


# B407.94: simulation-only world +Y correction.
import json as _json94
import hashlib as _hash94
import numpy as _np94
from pathlib import Path as _Path94

_base_path94 = _Path94(
    "outputs/b407_mujoco/b407_12/"
    "B407_43_3_5_87/"
    "b407_87_original_collision_dynamic.json"
)

assert _base_path94.is_file(), "B40787_RESULT_MISSING"

_base94 = _json94.loads(_base_path94.read_text())

assert len(_base94["records"]) == 359

_scene94 = _Path94(_base94["scene"])

assert _hash94.sha256(
    _scene94.read_bytes()
).hexdigest() == _base94["scene_hash"]

_names94 = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

_jids94 = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in _names94
]

assert all(j >= 0 for j in _jids94)
assert len(aids) == 6

_qids94 = _np94.array(
    [int(m.jnt_qposadr[j]) for j in _jids94],
    dtype=int
)

_dofs94 = _np94.array(
    [int(m.jnt_dofadr[j]) for j in _jids94[:5]],
    dtype=int
)

_fixed94 = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip3"
)

assert _fixed94 >= 0

_ik94 = mujoco.MjData(m)

def _offset94(frame):
    if frame < 120:
        return 0.0
    if frame <= 140:
        return 16.0 * (frame - 119) / 21.0
    if frame <= 220:
        return 16.0
    if frame <= 240:
        return 16.0 * (240 - frame) / 20.0
    return 0.0

_delta94 = []
_max_error94 = 0.0
_max_joint_delta94 = 0.0

for _frame94, _row94 in enumerate(_base94["records"], 1):

    _qbase94 = _np94.deg2rad(
        _np94.asarray(_row94["actual_deg"], dtype=float)
    )

    assert _qbase94.shape == (6,)
    assert _np94.isfinite(_qbase94).all()

    _offset_y94 = _offset94(_frame94)

    if _offset_y94 == 0.0:
        _delta94.append(_np94.zeros(5))
        continue

    _ik94.qpos[:] = m.qpos0
    _ik94.qpos[_qids94] = _qbase94

    mujoco.mj_forward(m, _ik94)

    _target94 = (
        _ik94.geom_xpos[_fixed94].copy()
        + _np94.array([0.0, _offset_y94 / 1000.0, 0.0])
    )

    for _ in range(120):

        mujoco.mj_forward(m, _ik94)

        _error94 = (
            _target94 - _ik94.geom_xpos[_fixed94]
        )

        if _np94.linalg.norm(_error94) < 0.00015:
            break

        _jp94 = _np94.zeros((3, m.nv))
        _jr94 = _np94.zeros((3, m.nv))

        mujoco.mj_jacGeom(
            m, _ik94, _jp94, _jr94, _fixed94
        )

        _J94 = _jp94[:, _dofs94]

        _dq94 = _J94.T @ _np94.linalg.solve(
            _J94 @ _J94.T + 1e-5 * _np94.eye(3),
            _error94
        )

        _dq94 = _np94.clip(
            _dq94, -0.035, 0.035
        )

        _candidate94 = (
            _ik94.qpos[_qids94[:5]].copy()
            + _dq94
        )

        for _k94, _jid94 in enumerate(_jids94[:5]):
            if m.jnt_limited[_jid94]:

                _lo94, _hi94 = m.jnt_range[_jid94]

                _candidate94[_k94] = _np94.clip(
                    _candidate94[_k94],
                    _lo94,
                    _hi94
                )

        _ik94.qpos[_qids94[:5]] = _candidate94

    mujoco.mj_forward(m, _ik94)

    _final_error94 = float(
        _np94.linalg.norm(
            _target94 - _ik94.geom_xpos[_fixed94]
        ) * 1000
    )

    _max_error94 = max(
        _max_error94,
        _final_error94
    )

    _joint_delta94 = (
        _ik94.qpos[_qids94[:5]]
        - _qbase94[:5]
    )

    _max_joint_delta94 = max(
        _max_joint_delta94,
        float(_np94.max(
            _np94.abs(
                _np94.rad2deg(_joint_delta94)
            )
        ))
    )

    _delta94.append(_joint_delta94.copy())

assert len(_delta94) == 359
assert _max_error94 < 0.5, (
    "IK_ERROR_TOO_LARGE",
    _max_error94
)

print("B40794_IK_PRECOMPUTE: PASS", flush=True)
print(
    "B40794_MAX_IK_ERROR_MM:",
    round(_max_error94, 4),
    flush=True
)
print(
    "B40794_MAX_JOINT_DELTA_DEG:",
    round(_max_joint_delta94, 4),
    flush=True
)


# B407.101: diagnostic mesh collision ablation.
# GEOM_53 is expected to be the moving-jaw mesh.
import mujoco as _mj101

_gid101 = 53

assert m.ngeom > _gid101, "GEOM53_ID_OUT_OF_RANGE"

_body101 = _mj101.mj_id2name(
    m,
    _mj101.mjtObj.mjOBJ_BODY,
    int(m.geom_bodyid[_gid101])
)

assert (
    _body101 is not None
    and "moving_jaw" in _body101.lower()
), ("UNEXPECTED_GEOM53_BODY", _body101)

assert int(m.geom_type[_gid101]) == int(
    _mj101.mjtGeom.mjGEOM_MESH
), "GEOM53_NOT_MESH"

_old_type101 = int(m.geom_contype[_gid101])
_old_affinity101 = int(m.geom_conaffinity[_gid101])

assert (
    _old_type101 != 0 or _old_affinity101 != 0
), "GEOM53_ALREADY_DISABLED"

m.geom_contype[_gid101] = 0
m.geom_conaffinity[_gid101] = 0

assert int(m.geom_contype[_gid101]) == 0
assert int(m.geom_conaffinity[_gid101]) == 0

print("========== B407.101 ABLATION ==========", flush=True)
print("GEOM_ID: 53", flush=True)
print("GEOM_BODY:", _body101, flush=True)
print("ORIGINAL_CONTYPE:", _old_type101, flush=True)
print("ORIGINAL_CONAFFINITY:", _old_affinity101, flush=True)
print("GEOM53_COLLISION: OFF", flush=True)
print("OTHER_GEOMS: UNCHANGED", flush=True)
print("Y16_CONTROL: PRESERVED", flush=True)
print("XML_MODIFIED: NO", flush=True)

for step, action in enumerate(actions):

    ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert ctrl.shape == (6,)
    assert np.isfinite(ctrl).all()

    # B407.43.3.5.34:
    # No shoulder_pan offset.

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

    # B407.94 diagnostic control correction
    ctrl = np.asarray(ctrl, dtype=float).copy()
    assert ctrl.shape == (6,)
    ctrl[:5] += _delta94[step]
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

report_path = OUT / "b407_101_y16_geom53_off.json"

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
