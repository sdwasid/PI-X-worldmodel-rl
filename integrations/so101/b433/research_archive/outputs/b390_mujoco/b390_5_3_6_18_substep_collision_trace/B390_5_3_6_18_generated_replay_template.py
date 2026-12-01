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




def run_episode(episode_id, object_offset_mm, registered_joint_targets, registered_gripper_targets, cartesian_lift_mm, cartesian_lift_frames, post_latch_hold_frames, reference_q0, registration_meta, output_dir, table_cache):
    ROOT = Path("outputs/b386_mujoco/b386_9_84")

    SCENE = ROOT / "scene_v15_shifted_wall" / "scene_b388_1_gap50.xml"

    DATA = (
        Path.home()
        / ".cache/huggingface/lerobot/local"
        / "so101_pick_place_left_to_right_final75"
        / "data/chunk-000/file-000.parquet"
    )

    OUT = Path(output_dir)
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

    table = table_cache

    eps = np.asarray(table["episode_index"].to_numpy(), dtype=int)
    frames = np.asarray(table["frame_index"].to_numpy(), dtype=int)

    indices = np.flatnonzero(eps == int(episode_id))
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
    print("EPISODE:", int(episode_id))
    print("FRAMES:", len(actions))
    print("STATE:", states.shape)
    print("ACTION:", actions.shape)

    # --------------------------------------------------
    # 2. LOAD B386.70 CANDIDATE MODEL
    # --------------------------------------------------

    m = mujoco.MjModel.from_xml_path(str(SCENE))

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
    q0_raw = np.asarray(act_to_mujoco(states[0], m), dtype=float)
    reference_q0 = np.asarray(reference_q0, dtype=float)
    registered_joint_targets = np.asarray(registered_joint_targets, dtype=float)
    registered_gripper_targets = np.asarray(registered_gripper_targets, dtype=float)
    assert q0_raw.shape == (6,)
    assert reference_q0.shape == (6,)
    assert registered_joint_targets.shape == (len(actions), 5)
    assert registered_gripper_targets.shape == (len(actions),)
    assert np.isfinite(reference_q0).all()
    assert np.isfinite(registered_joint_targets).all()
    assert np.isfinite(registered_gripper_targets).all()

    # Preserve the exact measured initial state for every episode.
    q0 = q0_raw.copy()
    assert q0.shape == (6,)
    assert np.isfinite(q0).all()

    d.qpos[qids] = q0
    d.qvel[:] = 0
    d.ctrl[aids] = q0

    # B389.6: isolated object-local Y offset experiment
    # Offset: 0.0 mm

    OBJECT_OFFSET_LOCAL_MM = np.asarray(object_offset_mm, dtype=float)
    assert OBJECT_OFFSET_LOCAL_MM.shape == (3,)
    assert np.isfinite(OBJECT_OFFSET_LOCAL_MM).all()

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

    print("B390.5.3.6.2 FIXED OBJECT OFFSET MM:", OBJECT_OFFSET_LOCAL_MM.tolist())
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
    STABLE_CONTACT_FRAMES = 3
    POST_LATCH_CLOSE_BIAS_RAD = 0.0

    gripper_latched = False
    gripper_latch_step = None
    gripper_latch_target = None
    gripper_latch_arm_q = None
    gripper_latch_gripper_pos = None
    gripper_latch_gripper_rot = None

    gripper_latch_anchor_local = None
    fixed_pad_anchor_object_local = None
    moving_pad_anchor_object_local = None
    max_fixed_pad_material_slip_mm = 0.0
    max_moving_pad_material_slip_mm = 0.0

    gripper_latch_object_xyz = None
    object_displacement_at_latch_mm = None

    balanced_contact_streak = 0
    max_relative_slip_mm = 0.0


    def shoulder_pan_offset(frame):
        return 0.0


    for step, action in enumerate(actions):

        ctrl = np.asarray(
            act_to_mujoco(action, m),
            dtype=float,
        ).reshape(-1)

        assert ctrl.shape == (6,)
        # Episode-specific approach and grasp target.
        ctrl[:5] = registered_joint_targets[step]
        ctrl[5] = registered_gripper_targets[step]

        # After latch, retain the captured grasp and lift vertically in
        # Cartesian space from this episode's own measured gripper pose.
        # EP37 remains the untouched ACT reference baseline.
        if (
            gripper_latched
            and not registration_meta.get("reference_episode_act_passthrough", False)
            and gripper_latch_gripper_pos is not None
            and gripper_latch_gripper_rot is not None
        ):
            elapsed = max(0, step + 1 - int(gripper_latch_step))
            lift_elapsed = max(0, elapsed - int(post_latch_hold_frames))
            u = float(np.clip(lift_elapsed / max(1, int(cartesian_lift_frames)), 0.0, 1.0))
            lift_u = u*u*u*(10.0 - 15.0*u + 6.0*u*u)
            target_p = gripper_latch_gripper_pos + np.array(
                [0.0, 0.0, float(cartesian_lift_mm) * 0.001 * lift_u],
                dtype=float,
            )
            target_R = gripper_latch_gripper_rot

            # Damped least-squares IK using the current simulated joint state.
            # Temporarily change qpos for FK/Jacobian evaluation, then restore
            # the physical simulation state before the normal MuJoCo step.
            saved_qpos = d.qpos.copy()
            saved_qvel = d.qvel.copy()
            q_work = saved_qpos[qids[:5]].copy()
            lift_joint_names = [
                "shoulder_pan", "shoulder_lift", "elbow_flex",
                "wrist_flex", "wrist_roll",
            ]
            lift_jids = np.asarray([
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in lift_joint_names
            ], dtype=int)
            if np.any(lift_jids < 0):
                raise RuntimeError("CARTESIAN_LIFT_JOINTS_MISSING")
            lift_dofs = np.asarray([int(m.jnt_dofadr[j]) for j in lift_jids], dtype=int)
            lift_lo = np.full(5, -np.inf, dtype=float)
            lift_hi = np.full(5, np.inf, dtype=float)
            for j in range(5):
                if bool(m.jnt_limited[lift_jids[j]]):
                    lift_lo[j] = float(m.jnt_range[lift_jids[j], 0]) + 0.01
                    lift_hi[j] = float(m.jnt_range[lift_jids[j], 1]) - 0.01
            lift_body_id = int(
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            )
            if lift_body_id < 0:
                raise RuntimeError("CARTESIAN_LIFT_GRIPPER_BODY_MISSING")

            lift_pos_error = float("inf")
            lift_rot_error = float("inf")
            lift_iterations = 0
            for lift_iterations in range(1, 19):
                d.qpos[qids[:5]] = q_work
                d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)
                cur_p = d.xpos[lift_body_id].copy()
                cur_R = d.xmat[lift_body_id].reshape(3, 3).copy()
                ep = target_p - cur_p
                er = 0.5 * (
                    np.cross(cur_R[:, 0], target_R[:, 0])
                    + np.cross(cur_R[:, 1], target_R[:, 1])
                    + np.cross(cur_R[:, 2], target_R[:, 2])
                )
                lift_pos_error = float(np.linalg.norm(ep))
                lift_rot_error = float(np.linalg.norm(er))
                if lift_pos_error <= 0.0015 and lift_rot_error <= 0.025:
                    break
                jp = np.zeros((3, m.nv), dtype=float)
                jr = np.zeros((3, m.nv), dtype=float)
                mujoco.mj_jacBody(m, d, jp, jr, lift_body_id)
                weight = 0.08
                J = np.vstack((jp[:, lift_dofs], weight * jr[:, lift_dofs]))
                err = np.concatenate((ep, weight * er))
                try:
                    dq = J.T @ np.linalg.solve(
                        J @ J.T + 0.025**2 * np.eye(6), err
                    )
                except np.linalg.LinAlgError:
                    break
                q_work = np.clip(q_work + np.clip(dq, -0.04, 0.04), lift_lo, lift_hi)

            d.qpos[:] = saved_qpos
            d.qvel[:] = saved_qvel
            mujoco.mj_forward(m, d)
            ctrl[:5] = q_work
            if gripper_latch_target is not None:
                ctrl[5] = float(gripper_latch_target)

            registration_meta["cartesian_lift_last_position_error_mm"] = (
                float(lift_pos_error * 1000.0)
            )
            registration_meta["cartesian_lift_last_orientation_error_deg"] = (
                float(np.rad2deg(lift_rot_error))
            )
            registration_meta["cartesian_lift_last_iterations"] = int(lift_iterations)
            registration_meta["cartesian_lift_command_mm"] = float(
                cartesian_lift_mm * lift_u
            )
        assert np.isfinite(ctrl).all()

        # Preserve ACT control for joints 1-5.
        # Hold the gripper target after dual-pad contact.
        if gripper_latched:
            ctrl[5] = gripper_latch_target

        ctrl[0] += np.deg2rad(
            shoulder_pan_offset(step + 1)
        )
        # B390.6.18: preserve the reference ACT path exactly; for registered
        # episodes, ramp actuator position targets across physics substeps.
        # This avoids a full-frame setpoint step being applied for all 30 substeps.
        ctrl_prev = d.ctrl[aids].copy()
        object_frame_start = d.geom_xpos[object_gid].copy()
        object_substep_max_displacement_mm = 0.0
        object_substep_max_speed_m_s = 0.0
        substep_contact_trace = []
        object_dofadr = int(m.jnt_dofadr[object_free_joint_id])

        if registration_meta.get("reference_episode_act_passthrough", False):
            d.ctrl[aids] = ctrl
            for _substep in range(SUBSTEPS):
                mujoco.mj_step(m, d)

                # Diagnostic-only tracing. Preserve original ACT control.
                _obj_pos = d.geom_xpos[object_gid].copy()
                _disp_mm = float(np.linalg.norm(
                    _obj_pos - object_frame_start
                ) * 1000.0)
                object_substep_max_displacement_mm = max(
                    object_substep_max_displacement_mm, _disp_mm
                )

                _obj_vel = d.qvel[
                    object_dofadr:object_dofadr + 3
                ].copy()
                _speed = float(np.linalg.norm(_obj_vel))
                object_substep_max_speed_m_s = max(
                    object_substep_max_speed_m_s, _speed
                )

                for _ci in range(d.ncon):
                    _contact = d.contact[_ci]
                    _g1, _g2 = int(_contact.geom1), int(_contact.geom2)
                    if _g1 != object_gid and _g2 != object_gid:
                        continue

                    _other = _g2 if _g1 == object_gid else _g1
                    _other_name = (
                        mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_GEOM, _other
                        ) or f"geom_{_other}"
                    )
                    _force = np.zeros(6)
                    mujoco.mj_contactForce(m, d, _ci, _force)

                    substep_contact_trace.append({
                        "substep": int(_substep),
                        "other_geom": _other_name,
                        "distance_mm": round(
                            float(_contact.dist * 1000.0), 4
                        ),
                        "normal_force_N": round(
                            abs(float(_force[0])), 4
                        ),
                        "object_xyz_mm": np.round(
                            _obj_pos * 1000.0, 3
                        ).tolist(),
                        "object_linear_velocity_m_s": np.round(
                            _obj_vel, 6
                        ).tolist(),
                    })
        else:
            for _substep in range(SUBSTEPS):
                _alpha = float(_substep + 1) / float(SUBSTEPS)
                d.ctrl[aids] = ctrl_prev + _alpha * (ctrl - ctrl_prev)
                mujoco.mj_step(m, d)

                _obj_pos = d.geom_xpos[object_gid].copy()
                _disp_mm = float(np.linalg.norm(_obj_pos - object_frame_start) * 1000.0)
                object_substep_max_displacement_mm = max(
                    object_substep_max_displacement_mm, _disp_mm
                )
                _obj_vel = d.qvel[object_dofadr:object_dofadr + 3].copy()
                _speed = float(np.linalg.norm(_obj_vel))
                object_substep_max_speed_m_s = max(
                    object_substep_max_speed_m_s, _speed
                )

                # Capture transient object contacts at every physics substep,
                # not only at the end of the 30-substep control frame.
                for _ci in range(d.ncon):
                    _contact = d.contact[_ci]
                    _g1, _g2 = int(_contact.geom1), int(_contact.geom2)
                    if _g1 != object_gid and _g2 != object_gid:
                        continue
                    _other = _g2 if _g1 == object_gid else _g1
                    _other_name = (
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, _other)
                        or f"geom_{_other}"
                    )
                    _force = np.zeros(6)
                    mujoco.mj_contactForce(m, d, _ci, _force)
                    substep_contact_trace.append({
                        "substep": int(_substep),
                        "other_geom": _other_name,
                        "distance_mm": round(float(_contact.dist * 1000.0), 4),
                        "normal_force_N": round(abs(float(_force[0])), 4),
                        "object_xyz_mm": np.round(_obj_pos * 1000.0, 3).tolist(),
                        "object_linear_velocity_m_s": np.round(_obj_vel, 6).tolist(),
                    })
            d.ctrl[aids] = ctrl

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
                fixed_pad_force = max(
                    fixed_pad_force, normal_force
                )

            elif other == moving_pad_gid:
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
                fixed_hit
                and moving_hit
                and min_force >= MIN_PAD_FORCE_N
                and force_ratio <= MAX_PAD_FORCE_RATIO
            )

            if balanced_now:
                balanced_contact_streak += 1
            else:
                balanced_contact_streak = 0

            if balanced_contact_streak >= STABLE_CONTACT_FRAMES:

                gripper_latched = True
                gripper_latch_step = step + 1
                gripper_latch_arm_q = d.qpos[qids[:5]].copy()
                gripper_latch_body_id = int(
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
                )
                mujoco.mj_forward(m, d)
                gripper_latch_gripper_pos = d.xpos[gripper_latch_body_id].copy()
                gripper_latch_gripper_rot = (
                    d.xmat[gripper_latch_body_id].reshape(3, 3).copy()
                )
                registration_meta["cartesian_lift_latch_position_m"] = (
                    gripper_latch_gripper_pos.tolist()
                )
                registration_meta["cartesian_lift_latch_orientation"] = (
                    gripper_latch_gripper_rot.tolist()
                )
                gripper_latch_target = (
                float(d.ctrl[aids[5]])
                - POST_LATCH_CLOSE_BIAS_RAD
            )

                R = d.xmat[fixed_body].reshape(3, 3)

                gripper_latch_anchor_local = (
                    R.T @ (object_xyz - d.xpos[fixed_body])
                )

                gripper_latch_object_xyz = object_xyz.copy()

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

        records.append({
            "step": step + 1,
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
            "substep_contact_trace": substep_contact_trace,
            "object_substep_max_displacement_mm": float(object_substep_max_displacement_mm),
            "object_substep_max_speed_m_s": float(object_substep_max_speed_m_s),
            "object_linear_velocity_m_s": d.qvel[object_dofadr:object_dofadr + 3].tolist(),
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
        "stage": "B390.5.3.6.2_fixed_object_joint_registration",
        "mujoco_version": mujoco.__version__,
        "scene": str(SCENE),
        "scene_hash": scene_hash,
        "episode": int(episode_id),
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

    report["trajectory_registration"] = registration_meta
    report["trajectory_registration"]["q0_raw_rad"] = q0_raw.tolist()
    report["trajectory_registration"]["q0_registered_rad"] = q0.tolist()
    report["gripper_collision_mode"] = "pad_only"
    report["disabled_nonpad_gripper_geoms"] = disabled_gripper_geom_names

    report_path = OUT / f"EP{int(episode_id):02d}.json"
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

    return loaded
