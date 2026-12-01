#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B390.5.3.6.19.20: all-pair minimum-slack collision linearization and trajectory repair.

Offline MuJoCo replay only. ACTIVE_SCALE must be exactly 0.0.
Each non-reference episode searches multiple demonstrated contact frames and
optimizes bilateral pad geometry with an object-between-pads constraint, lateral
centering, and jaw-axis alignment. EP37 remains an untouched reference baseline.
"""
from __future__ import annotations
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import mujoco
import pyarrow.parquet as pq

EPISODES = [0, 18, 37, 56, 74]
REFERENCE_EPISODE = 37
EXPECTED_SCENE_HASH = "a8738da72e04bf081a012c36fe9ac97fc238201237c959529f85f01304c562cf"
PROJECT = Path.cwd()
TEMPLATE = PROJECT / "outputs/b390_mujoco/b390_5_3_6_19_21_top_entry_collision_free_trajectory_planner/B39061921_generated_replay_template.py"
SCENE = PROJECT / "outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall/scene_b388_1_gap50.xml"
DATA = Path.home() / ".cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75/data/chunk-000/file-000.parquet"
ADAPTER_DIR = PROJECT / "outputs/b379_mujoco"
PREVIOUS_OUT = PROJECT / "outputs/b390_mujoco/b390_5_3_6_4_grasp_anchor_registration"
PREVIOUS_REGISTERED_DIR = PREVIOUS_OUT / "registered_grasp_anchor"
PREVIOUS_SUMMARY = PREVIOUS_OUT / "B390_5_3_6_4_contact_anchor_summary.json"
OUT = PROJECT / "outputs/b390_mujoco/b390_5_3_6_19_21_top_entry_collision_free_trajectory_planner"
REGISTERED_DIR = OUT / "registered_contact_geometry"
OBJECT_OFFSET_MM = np.array([8.0, -2.0, 8.0], dtype=float)
GRIPPER_CLOSE_GAP_MM = 60.0
MAX_ACCEPTABLE_RELATIVE_SLIP_MM = 40.0
TRACKING_SETTLE_TOL_DEG = 2.0
TRACKING_SETTLE_WINDOW = 5
SETTLE_HOLD_FRAMES = 5
# Keep the demonstrated ACT approach unchanged until the final approach window.
# The correction then ramps smoothly to the optimized contact pose.
APPROACH_CORRECTION_WINDOW_FRAMES = 32
PRE_CLOSE_MAX_OBJECT_DISPLACEMENT_MM = 2.0
GRIPPER_BLEND_FRAMES = 30
CARTESIAN_LIFT_MM = 100.0
CARTESIAN_LIFT_FRAMES = 90
POST_LATCH_HOLD_FRAMES = 12
# Keep shoulder/elbow/wrist-flex search conservative. Only wrist-roll receives
# a wider offline search window to rotate the jaw opening toward the short axis.
# MuJoCo's actual joint limits remain hard bounds in every case.
CONTACT_OPTIMIZER_MAX_DELTA_RAD = 1.00
CONTACT_WRIST_ROLL_MAX_DELTA_RAD = 1.55
CONTACT_REGULARIZATION_MM_PER_RAD = 2.5
CONTACT_CANDIDATE_TOP_K = 18
CONTACT_CANDIDATE_MIN_FRAME = 20
CONTACT_CANDIDATE_MAX_FRAME = 300
CONTACT_GAP_ACCEPT_MM = 1.5
# MuJoCo's pad/object signed distance can be negative at a stable compliant
# contact. Permit bounded penetration observed in successful dynamic replays.
CONTACT_PENETRATION_ALLOW_MM = 6.0
CONTACT_LATERAL_ACCEPT_MM = 6.0
CONTACT_SIDE_ACCEPT_MM = 10.0
CONTACT_AXIS_ALIGNMENT_MIN = 0.80
# B390.6.19 collision guards.
COLLISION_BIN_PREFIX = (
    "b386_visual_bin1_",
    "b386_visual_bin2_",
)
COLLISION_ALLOWED_OBJECT_CONTACTS = {
    "fixed_jaw_sph_tip3", "moving_jaw_sph_tip3", "b386_table"
}

ORIENTATION_WEIGHT = 0.06
DAMPING = 0.025
MAX_IK_ITERS = 100
MAX_DQ = 0.12
POS_TOL_M = 0.0025
ROT_TOL_RAD = np.deg2rad(12.0)
LIMIT_MARGIN = np.deg2rad(0.25)

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def signed_contact_gap_valid(gap_mm):
    """Accept near-contact and bounded pad penetration seen in stable replay."""
    gap_mm = float(gap_mm)
    return bool(
        np.isfinite(gap_mm)
        and -CONTACT_PENETRATION_ALLOW_MM <= gap_mm <= CONTACT_GAP_ACCEPT_MM
    )


def dynamic_grasp_success(
    *, finite, frames, latched, both_pad_frames, lift_mm,
    nonpad_frames, ik_limit_violations, max_slip_mm,
    contact_geometry_feasible, preclose_object_displacement_mm=0.0,
):
    """Final acceptance: static geometry is a gate, dynamic contact proves it."""
    return bool(
        finite
        and int(frames) == 359
        and bool(latched)
        and int(both_pad_frames) >= 30
        and float(lift_mm) >= 30.0
        and int(nonpad_frames) == 0
        and int(ik_limit_violations) == 0
        and float(max_slip_mm) <= MAX_ACCEPTABLE_RELATIVE_SLIP_MM
        and bool(contact_geometry_feasible)
        and float(preclose_object_displacement_mm)
            <= PRE_CLOSE_MAX_OBJECT_DISPLACEMENT_MM
    )

def patch_template():
    require(TEMPLATE.is_file(), f"TEMPLATE_MISSING: {TEMPLATE}")
    s = TEMPLATE.read_text(encoding="utf-8")

    old = "def run_episode(episode_id, object_offset_mm, registered_joint_targets, reference_q0, registration_meta, output_dir, table_cache):"
    new = "def run_episode(episode_id, object_offset_mm, registered_joint_targets, registered_gripper_targets, cartesian_lift_mm, cartesian_lift_frames, post_latch_hold_frames, reference_q0, registration_meta, output_dir, table_cache):"
    require(s.count(old) == 1, "TEMPLATE_SIGNATURE_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """    q0_raw = np.asarray(act_to_mujoco(states[0], m), dtype=float)
    reference_q0 = np.asarray(reference_q0, dtype=float)
    registered_joint_targets = np.asarray(registered_joint_targets, dtype=float)
    assert q0_raw.shape == (6,)
    assert reference_q0.shape == (6,)
    assert registered_joint_targets.shape == (len(actions), 5)
    assert np.isfinite(reference_q0).all()
    assert np.isfinite(registered_joint_targets).all()

    # EP37 retains its original ACT initial state. Other trajectories begin
    # at their own first registered IK target, avoiding a discontinuous jump
    # from EP37's initial arm pose to a different transformed path.
    if registration_meta.get("reference_episode_act_passthrough", False):
        q0 = q0_raw.copy()
    else:
        q0 = q0_raw.copy()
        q0[:5] = registered_joint_targets[0]
    assert q0.shape == (6,)
    assert np.isfinite(q0).all()"""
    new = """    q0_raw = np.asarray(act_to_mujoco(states[0], m), dtype=float)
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
    assert np.isfinite(q0).all()"""
    require(s.count(old) == 1, "TEMPLATE_Q0_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """        # Use constrained Cartesian-IK arm targets; preserve original ACT gripper.
        ctrl[:5] = registered_joint_targets[step]
        assert np.isfinite(ctrl).all()"""
    new = """        # Episode-specific approach and grasp target.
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
        assert np.isfinite(ctrl).all()"""
    require(s.count(old) == 1, "TEMPLATE_ACTION_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """    gripper_latch_target = None"""
    new = """    gripper_latch_target = None
    gripper_latch_arm_q = None
    gripper_latch_gripper_pos = None
    gripper_latch_gripper_rot = None"""
    require(s.count(old) == 1, "TEMPLATE_LATCH_INIT_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """                gripper_latched = True
                gripper_latch_step = step + 1"""
    new = """                gripper_latched = True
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
                )"""
    require(s.count(old) == 1, "TEMPLATE_LATCH_CAPTURE_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    ns = {"__name__": "__b390_5_3_6_16_template__"}
    exec(compile(s, str(TEMPLATE), "exec"), ns)
    require(callable(ns.get("run_episode")), "RUN_EPISODE_NOT_FOUND")
    return ns["run_episode"], s

def episode_data(table, ep):
    eps = np.asarray(table["episode_index"].to_numpy(), dtype=int)
    frames = np.asarray(table["frame_index"].to_numpy(), dtype=int)
    idx = np.flatnonzero(eps == ep)
    require(len(idx) == 359, f"EP{ep:02d}_FRAME_COUNT={len(idx)}")
    idx = idx[np.argsort(frames[idx])]
    require(int(frames[idx[0]]) == 0, f"EP{ep:02d}_FIRST_FRAME_NOT_ZERO")
    states = np.asarray([table["observation.state"][int(i)].as_py() for i in idx], dtype=float)
    actions = np.asarray([table["action"][int(i)].as_py() for i in idx], dtype=float)
    require(states.shape == (359, 6) and actions.shape == (359, 6), f"EP{ep:02d}_SHAPE")
    require(np.isfinite(states).all() and np.isfinite(actions).all(), f"EP{ep:02d}_NONFINITE")
    return states, actions

def rot_log(R):
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    a = float(np.arccos(c))
    v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    if a < 1e-8:
        return 0.5 * v
    if abs(np.sin(a)) < 1e-8:
        vals, vecs = np.linalg.eig(R)
        axis = np.real(vecs[:, int(np.argmin(np.abs(vals - 1.0)))])
        axis /= max(np.linalg.norm(axis), 1e-12)
        return a * axis
    return a * v / (2.0 * np.sin(a))


def rot_exp(w):
    """SO(3) exponential map for a rotation vector."""
    w = np.asarray(w, dtype=float)
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        return np.eye(3) + np.array([
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ])
    x, y, z = w / theta
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def smoothstep5(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u*u*u*(10.0 - 15.0*u + 6.0*u*u)


def fk_poses(m, d, qids, body_id, qframes):
    out = []
    for q in qframes:
        d.qpos[qids] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        out.append((d.xpos[body_id].copy(), d.xmat[body_id].reshape(3,3).copy()))
    return out

def pad_object_gaps(m, d, qids, fixed_pad_gid, moving_pad_gid, object_gid, qframes):
    """Measure both pad-proxy to object signed surface gaps at every frame."""
    rows = []
    fromto = np.zeros(6, dtype=float)
    for frame, q in enumerate(qframes):
        d.qpos[qids] = np.asarray(q, dtype=float)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        fixed_gap = float(mujoco.mj_geomDistance(
            m, d, int(fixed_pad_gid), int(object_gid), 1.0, fromto
        ))
        moving_gap = float(mujoco.mj_geomDistance(
            m, d, int(moving_pad_gid), int(object_gid), 1.0, fromto
        ))
        rows.append({
            "frame_index": int(frame),
            "fixed_pad_gap_mm": fixed_gap * 1000.0,
            "moving_pad_gap_mm": moving_gap * 1000.0,
            "bilateral_gap_score_mm": (abs(fixed_gap) + abs(moving_gap)) * 1000.0,
        })
    return rows


def solve_ik(m, d, qids, jids, dofs, body_id, p_target, R_target, seed, grip):
    q = np.asarray(seed, dtype=float).copy()
    lo, hi = np.full(5, -np.inf), np.full(5, np.inf)
    for k, jid in enumerate(jids[:5]):
        if bool(m.jnt_limited[jid]):
            lo[k] = m.jnt_range[jid, 0] + LIMIT_MARGIN
            hi[k] = m.jnt_range[jid, 1] - LIMIT_MARGIN
    require(np.all(lo < hi), "BAD_JOINT_LIMITS")
    q = np.clip(q, lo, hi)
    best_q, best_cost = q.copy(), float("inf")
    best_pe, best_re, converged, clipped = float("inf"), float("inf"), False, False

    for _ in range(MAX_IK_ITERS):
        d.qpos[qids[:5]] = q
        d.qpos[qids[5]] = float(grip)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        p = d.xpos[body_id].copy()
        R = d.xmat[body_id].reshape(3,3).copy()
        ep = p_target - p
        er = rot_log(R_target @ R.T)
        pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        cost = pe*pe + (ORIENTATION_WEIGHT*re)**2
        if cost < best_cost:
            best_q, best_cost, best_pe, best_re = q.copy(), cost, pe, re
        if pe <= POS_TOL_M and re <= ROT_TOL_RAD:
            best_q, best_pe, best_re, converged = q.copy(), pe, re, True
            break

        jp, jr = np.zeros((3,m.nv)), np.zeros((3,m.nv))
        mujoco.mj_jacBody(m, d, jp, jr, body_id)
        J = np.vstack((jp[:,dofs], ORIENTATION_WEIGHT*jr[:,dofs]))
        e = np.concatenate((ep, ORIENTATION_WEIGHT*er))
        try:
            dq = J.T @ np.linalg.solve(J@J.T + DAMPING**2*np.eye(6), e)
        except np.linalg.LinAlgError:
            break
        dq = np.clip(dq, -MAX_DQ, MAX_DQ)
        q_next = q + dq
        q_clamped = np.clip(q_next, lo, hi)
        clipped |= not np.allclose(q_next, q_clamped, atol=1e-12, rtol=0.0)
        q = q_clamped

    return best_q, {
        "converged": bool(converged),
        "position_error_mm": best_pe*1000.0,
        "orientation_error_deg": float(np.rad2deg(best_re)),
        "joint_limit_clipped": bool(clipped),
    }


def shift_series(values, shift_frames):
    """Shift a 1-D command sequence; positive delays closure, negative advances it."""
    values = np.asarray(values, dtype=float)
    require(values.ndim == 1 and len(values) == 359, "GRIPPER_SEQUENCE_SHAPE")
    shift_frames = int(shift_frames)
    out = np.empty_like(values)
    if shift_frames > 0:
        k = min(shift_frames, len(values))
        out[:k] = values[0]
        out[k:] = values[:len(values)-k]
    elif shift_frames < 0:
        k = min(-shift_frames, len(values))
        out[:-k] = values[k:]
        out[-k:] = values[-1]
    else:
        out[:] = values
    require(np.isfinite(out).all(), "SHIFTED_GRIPPER_NONFINITE")
    return out


def first_close_frame(report, threshold_mm=60.0):
    records = report.get("records", [])
    gaps = [float(r["jaw_gap_mm"]) for r in records]
    hits = [i for i, gap in enumerate(gaps) if gap < threshold_mm]
    require(bool(hits), f"GRIPPER_CLOSE_ONSET_NOT_FOUND_LT_{threshold_mm}MM")
    return int(hits[0])

def tracking_settle_frame(report, anchor_frame):
    """First post-anchor frame with 5 consecutive arm tracking errors <= 2 deg."""
    records = report.get("records", [])
    require(len(records) == 359, "SETTLE_REPORT_FRAME_COUNT")
    errors = np.asarray([r["tracking_error_deg"][:5] for r in records], dtype=float)
    require(errors.shape == (359, 5) and np.isfinite(errors).all(),
            "SETTLE_TRACKING_ERROR_INVALID")
    start = int(anchor_frame)
    for k in range(start, len(errors) - TRACKING_SETTLE_WINDOW + 1):
        if float(np.max(np.abs(errors[k:k + TRACKING_SETTLE_WINDOW]))) <= TRACKING_SETTLE_TOL_DEG:
            return int(k)
    raise RuntimeError(f"NO_SETTLE_FRAME_AFTER_ANCHOR_{start}")


def reference_gripper_profile(source, reference, settle_frame, reference_settle_frame, reference_close_frame):
    """Blend to EP37's complete gripper curve, aligned to measured arm settling."""
    source = np.asarray(source, dtype=float)
    reference = np.asarray(reference, dtype=float)
    require(source.shape == (359,) and reference.shape == (359,), "GRIPPER_PROFILE_SHAPE")
    target_close = int(settle_frame + reference_close_frame - reference_settle_frame)
    require(0 <= target_close < 359, f"BAD_TARGET_CLOSE_FRAME={target_close}")
    ref_idx = np.clip(np.arange(359) - int(settle_frame) + int(reference_settle_frame), 0, 358)
    mapped = reference[ref_idx]
    blend_start = max(0, target_close - GRIPPER_BLEND_FRAMES)
    out = source.copy()
    span = max(1, target_close - blend_start)
    for k in range(blend_start, 359):
        u = float(np.clip((k - blend_start) / span, 0.0, 1.0))
        alpha = u * u * (3.0 - 2.0 * u)
        out[k] = (1.0 - alpha) * source[k] + alpha * mapped[k]
    require(np.isfinite(out).all(), "RETIMED_GRIPPER_NONFINITE")
    return out, target_close, blend_start




def evaluate_pad_layout(
    fixed_xyz, moving_xyz, object_xyz, object_R, object_half_sizes,
    fixed_pad_radius_m, moving_pad_radius_m,
):
    """Pure geometry test: pads must oppose each other across a box object."""
    fixed_xyz = np.asarray(fixed_xyz, dtype=float).reshape(3)
    moving_xyz = np.asarray(moving_xyz, dtype=float).reshape(3)
    object_xyz = np.asarray(object_xyz, dtype=float).reshape(3)
    object_R = np.asarray(object_R, dtype=float).reshape(3, 3)
    object_half_sizes = np.asarray(object_half_sizes, dtype=float).reshape(3)

    jaw_vec = moving_xyz - fixed_xyz
    jaw_width = float(np.linalg.norm(jaw_vec))
    if jaw_width < 1e-8:
        return {
            "jaw_width_mm": jaw_width * 1000.0,
            "straddle_valid": False,
            "fixed_side_error_mm": 1e3,
            "moving_side_error_mm": 1e3,
            "lateral_center_error_mm": 1e3,
            "jaw_axis_alignment": 0.0,
            "jaw_axis_alignment_deg": 90.0,
            "fixed_projection_mm": 0.0,
            "moving_projection_mm": 0.0,
            "object_support_radius_mm": 0.0,
        }

    jaw_axis = jaw_vec / jaw_width
    fixed_proj = float(np.dot(fixed_xyz - object_xyz, jaw_axis))
    moving_proj = float(np.dot(moving_xyz - object_xyz, jaw_axis))
    obj_axis_local = object_R.T @ jaw_axis
    support_radius = float(np.dot(np.abs(obj_axis_local), object_half_sizes))
    fixed_side_error = fixed_proj + support_radius + float(fixed_pad_radius_m)
    moving_side_error = moving_proj - support_radius - float(moving_pad_radius_m)

    midpoint = 0.5 * (fixed_xyz + moving_xyz)
    midpoint_rel = midpoint - object_xyz
    lateral_vec = midpoint_rel - np.dot(midpoint_rel, jaw_axis) * jaw_axis
    lateral_error = float(np.linalg.norm(lateral_vec))

    # B390.6.19.6: lateral offset is not required to be near the object's
    # centerline. For an elongated object, the pads may contact anywhere
    # along the long-axis footprint while still opposing across the short axis.
    # Compute the available footprint in the actual lateral-offset direction.
    horizontal_half = np.asarray(object_half_sizes[:2], dtype=float)
    short_axis_index = int(np.argmin(horizontal_half))
    long_axis_index = 1 - short_axis_index
    if lateral_error > 1e-9:
        lateral_axis = lateral_vec / lateral_error
    else:
        long_axis_world = object_R[:, long_axis_index]
        lateral_axis = long_axis_world - np.dot(long_axis_world, jaw_axis) * jaw_axis
        lateral_norm = float(np.linalg.norm(lateral_axis))
        if lateral_norm < 1e-9:
            fallback = np.array([0.0, 0.0, 1.0])
            lateral_axis = fallback - np.dot(fallback, jaw_axis) * jaw_axis
            lateral_norm = float(np.linalg.norm(lateral_axis))
        lateral_axis = lateral_axis / max(lateral_norm, 1e-12)
    lateral_support_radius = float(
        np.dot(np.abs(object_R.T @ lateral_axis), object_half_sizes)
    )
    pad_edge_margin = max(float(fixed_pad_radius_m), float(moving_pad_radius_m))
    lateral_usable_radius = max(0.0, lateral_support_radius - pad_edge_margin)
    lateral_footprint_valid = bool(
        lateral_error <= lateral_usable_radius + 1e-9
    )

    # Critical fix: the old max(axis_x, axis_y) accepted either horizontal
    # principal axis equally. For an elongated object this preferred the LONG
    # axis, even when its support diameter exceeded the gripper opening.
    # Prefer the SHORT horizontal object axis so opposing pads can straddle it.
    alignment = float(np.clip(
        abs(float(np.dot(jaw_axis, object_R[:, short_axis_index]))), 0.0, 1.0
    ))
    long_axis_alignment = float(np.clip(
        abs(float(np.dot(jaw_axis, object_R[:, long_axis_index]))), 0.0, 1.0
    ))
    alignment_deg = float(np.rad2deg(np.arccos(alignment)))

    fixed_side_error_mm = fixed_side_error * 1000.0
    moving_side_error_mm = moving_side_error * 1000.0
    straddle_valid = bool(
        fixed_proj < 0.0
        and moving_proj > 0.0
        and abs(fixed_side_error_mm) <= CONTACT_SIDE_ACCEPT_MM
        and abs(moving_side_error_mm) <= CONTACT_SIDE_ACCEPT_MM
    )
    return {
        "jaw_width_mm": jaw_width * 1000.0,
        "straddle_valid": straddle_valid,
        "fixed_side_error_mm": float(fixed_side_error_mm),
        "moving_side_error_mm": float(moving_side_error_mm),
        "lateral_center_error_mm": lateral_error * 1000.0,
        "lateral_support_radius_mm": lateral_support_radius * 1000.0,
        "lateral_usable_radius_mm": lateral_usable_radius * 1000.0,
        "lateral_footprint_valid": lateral_footprint_valid,
        "jaw_axis_alignment": alignment,
        "jaw_axis_alignment_deg": alignment_deg,
        "jaw_axis_alignment_long_axis": long_axis_alignment,
        "preferred_object_axis": "x" if short_axis_index == 0 else "y",
        "short_horizontal_half_extent_mm": float(horizontal_half[short_axis_index] * 1000.0),
        "fixed_projection_mm": fixed_proj * 1000.0,
        "moving_projection_mm": moving_proj * 1000.0,
        "object_support_radius_mm": support_radius * 1000.0,
    }


def _contact_geometry_metrics(
    m, d, qids, fixed_pad_gid, moving_pad_gid, object_gid, q, closed_gripper_rad
):
    """Evaluate bilateral surface gaps and whether the object is truly between pads."""
    d.qpos[qids[:5]] = np.asarray(q, dtype=float)
    d.qpos[qids[5]] = float(closed_gripper_rad)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    fromto = np.zeros(6, dtype=float)
    fixed_gap = float(mujoco.mj_geomDistance(
        m, d, int(fixed_pad_gid), int(object_gid), 1.0, fromto
    )) * 1000.0
    moving_gap = float(mujoco.mj_geomDistance(
        m, d, int(moving_pad_gid), int(object_gid), 1.0, fromto
    )) * 1000.0

    fixed_xyz = d.geom_xpos[int(fixed_pad_gid)].copy()
    moving_xyz = d.geom_xpos[int(moving_pad_gid)].copy()
    object_xyz = d.geom_xpos[int(object_gid)].copy()
    object_R = d.geom_xmat[int(object_gid)].reshape(3, 3).copy()

    layout = evaluate_pad_layout(
        fixed_xyz, moving_xyz, object_xyz, object_R,
        np.asarray(m.geom_size[int(object_gid), :3], dtype=float),
        float(m.geom_size[int(fixed_pad_gid), 0]),
        float(m.geom_size[int(moving_pad_gid), 0]),
    )
    return {
        "fixed_pad_gap_mm": fixed_gap,
        "moving_pad_gap_mm": moving_gap,
        **layout,
    }


def optimize_pad_contact(
    m, d, qids, jids, fixed_pad_gid, moving_pad_gid, object_gid,
    seed_q, closed_gripper_rad, max_delta_rad=CONTACT_OPTIMIZER_MAX_DELTA_RAD,
):
    """Constrained multi-start optimization for opposing bilateral pad contact."""
    from scipy.optimize import least_squares

    seed_q = np.asarray(seed_q, dtype=float).reshape(5)
    saved_qpos = d.qpos.copy()
    saved_qvel = d.qvel.copy()

    lo = np.full(5, -np.inf, dtype=float)
    hi = np.full(5, np.inf, dtype=float)
    for k, jid in enumerate(jids[:5]):
        if bool(m.jnt_limited[jid]):
            lo[k] = float(m.jnt_range[jid, 0]) + LIMIT_MARGIN
            hi[k] = float(m.jnt_range[jid, 1]) - LIMIT_MARGIN
    per_joint_delta = np.full(5, float(max_delta_rad), dtype=float)
    per_joint_delta[4] = max(
        per_joint_delta[4], float(CONTACT_WRIST_ROLL_MAX_DELTA_RAD)
    )
    lo = np.maximum(lo, seed_q - per_joint_delta)
    hi = np.minimum(hi, seed_q + per_joint_delta)
    require(np.all(lo < hi), "CONTACT_OPTIMIZER_EMPTY_JOINT_BOUNDS")

    def residual(q):
        g = _contact_geometry_metrics(
            m, d, qids, fixed_pad_gid, moving_pad_gid,
            object_gid, q, closed_gripper_rad,
        )
        # B390.6.19.4: keep geometric residuals informative outside the
        # acceptance window. Hard clipping at +/-30 or +/-40 mm creates a
        # zero-gradient plateau; EP00's 52-60 mm lateral errors therefore
        # could not guide least_squares back toward the object.
        # Normalize large residuals smoothly without flattening their gradient.
        fixed_gap_raw = float(g["fixed_pad_gap_mm"])
        moving_gap_raw = float(g["moving_pad_gap_mm"])
        side_fixed_raw = float(g["fixed_side_error_mm"])
        side_moving_raw = float(g["moving_side_error_mm"])
        lateral_raw = max(
            0.0,
            float(g["lateral_center_error_mm"])
            - float(g["lateral_usable_radius_mm"]),
        )

        def smooth_scale(value, scale_mm):
            value = float(value)
            scale = float(scale_mm)
            return float(np.sign(value) * scale * np.arcsinh(value / scale))

        fixed_gap = smooth_scale(fixed_gap_raw, 15.0)
        moving_gap = smooth_scale(moving_gap_raw, 15.0)
        side_fixed = smooth_scale(side_fixed_raw, 20.0)
        side_moving = smooth_scale(side_moving_raw, 20.0)
        lateral = smooth_scale(lateral_raw, 20.0)

        # B390.6.19.5: prioritize a physically valid opposing jaw axis and
        # balanced bilateral gaps over lateral centering alone. In 19.4,
        # EP00's lateral error fell to 6.42 mm while axis alignment collapsed
        # to 0.692 and pad gaps diverged (-15.87,+6.34 mm).
        align = float((1.0 - g["jaw_axis_alignment"]) * 100.0)
        wrong_side = 0.0
        if g["fixed_projection_mm"] >= 0.0:
            wrong_side += g["fixed_projection_mm"] + 2.0
        if g["moving_projection_mm"] <= 0.0:
            wrong_side += abs(g["moving_projection_mm"]) + 2.0
        reg = CONTACT_REGULARIZATION_MM_PER_RAD * (q - seed_q)
        return np.concatenate((
            np.array([
                1.50 * fixed_gap,
                1.50 * moving_gap,
                1.25 * side_fixed,
                1.25 * side_moving,
                0.35 * lateral,
                align,
                5.0 * wrong_side,
            ], dtype=float),
            reg,
        ))

    # B390.6.19.4: deterministic joint-space/orientation multi-start with non-flat residuals.
    # Search wrist roll (jaw-axis orientation), wrist flex, shoulder pan,
    # and coordinated shoulder/elbow motion while retaining hard joint bounds.
    starts = [seed_q.copy()]
    offsets = [
        [0.0, 0.0, 0.0, 0.0, -0.80],
        [0.0, 0.0, 0.0, 0.0, -0.45],
        [0.0, 0.0, 0.0, 0.0, -0.22],
        [0.0, 0.0, 0.0, 0.0,  0.22],
        [0.0, 0.0, 0.0, 0.0,  0.45],
        [0.0, 0.0, 0.0, 0.0,  0.80],
        [0.0, 0.0, 0.0, -0.30, 0.0],
        [0.0, 0.0, 0.0,  0.30, 0.0],
        [0.0, 0.0, 0.0, -0.55, 0.0],
        [0.0, 0.0, 0.0,  0.55, 0.0],
        [0.18, 0.0, -0.18, 0.0, 0.0],
        [-0.18, 0.0, 0.18, 0.0, 0.0],
        [0.32, 0.0, -0.32, 0.0, 0.0],
        [-0.32, 0.0, 0.32, 0.0, 0.0],
        [0.0, 0.20, -0.10, -0.10, 0.0],
        [0.0, -0.20, 0.10, 0.10, 0.0],
        [0.16, -0.12, 0.12, -0.08, 0.35],
        [-0.16, 0.12, -0.12, 0.08, -0.35],
        [0.20, 0.10, -0.15, -0.10, -0.35],
        [-0.20, -0.10, 0.15, 0.10, 0.35],
        [0.10, -0.18, 0.18, 0.12, 0.55],
        [-0.10, 0.18, -0.18, -0.12, -0.55],
        [0.25, 0.0, -0.20, 0.20, 0.70],
        [-0.25, 0.0, 0.20, -0.20, -0.70],
        [0.0, 0.25, -0.20, -0.15, 0.70],
        [0.0, -0.25, 0.20, 0.15, -0.70],
    ]
    for offset in offsets:
        starts.append(seed_q + np.asarray(offset, dtype=float))

    # Clip and deduplicate starts so near-limit poses do not waste solver calls.
    unique_starts = []
    seen_starts = set()
    for start_q in starts:
        clipped_start = np.clip(start_q, lo, hi)
        key = tuple(np.round(clipped_start, 7))
        if key not in seen_starts:
            seen_starts.add(key)
            unique_starts.append(clipped_start)

    best = None
    try:
        for start_q in starts:
            fit = least_squares(
                residual,
                np.clip(start_q, lo, hi),
                bounds=(lo, hi),
                method="trf",
                max_nfev=120,
                ftol=1e-7,
                xtol=1e-7,
                gtol=1e-7,
            )
            metrics = _contact_geometry_metrics(
                m, d, qids, fixed_pad_gid, moving_pad_gid,
                object_gid, fit.x, closed_gripper_rad,
            )
            joint_delta = float(np.linalg.norm(fit.x - seed_q))
            gap_score = abs(metrics["fixed_pad_gap_mm"]) + abs(metrics["moving_pad_gap_mm"])
            side_score = abs(metrics["fixed_side_error_mm"]) + abs(metrics["moving_side_error_mm"])
            lateral_score = metrics["lateral_center_error_mm"]
            straddle_penalty = 0.0 if metrics["straddle_valid"] else 100.0
            axis_penalty = max(
                0.0, CONTACT_AXIS_ALIGNMENT_MIN - metrics["jaw_axis_alignment"]
            ) * 40.0
            geometry_score = (
                gap_score
                + 0.65 * side_score
                + 0.80 * lateral_score
                + straddle_penalty
                + axis_penalty
                + 3.0 * joint_delta
            )
            # Score actual endpoint bin-wall contacts inside the joint optimizer,
            # not only after selecting a pose. This makes collision count part
            # of the joint-space search objective while retaining hard gates.
            endpoint_collision = collision_report_at_q(
                m, d, qids, fit.x, closed_gripper_rad, object_gid
            )
            collision_penalty = 1000.0 * int(endpoint_collision["collision_count"])
            score = geometry_score + collision_penalty
            if best is None or score < best["score"]:
                best = {
                    "q": fit.x.copy(),
                    "score": float(score),
                    "geometry_score": float(geometry_score),
                    "collision_penalty": float(collision_penalty),
                    "endpoint_collision": endpoint_collision,
                    "metrics": metrics,
                    "optimizer_success": bool(fit.success),
                    "nfev": int(fit.nfev),
                    "joint_delta_rad": joint_delta,
                }
    finally:
        d.qpos[:] = saved_qpos
        d.qvel[:] = saved_qvel
        mujoco.mj_forward(m, d)

    require(best is not None, "CONTACT_OPTIMIZER_NO_CANDIDATE")
    g = best["metrics"]
    feasible = bool(
        g["straddle_valid"]
        and signed_contact_gap_valid(g["fixed_pad_gap_mm"])
        and signed_contact_gap_valid(g["moving_pad_gap_mm"])
        and bool(g["lateral_footprint_valid"])
        and abs(g["fixed_side_error_mm"]) <= CONTACT_SIDE_ACCEPT_MM
        and abs(g["moving_side_error_mm"]) <= CONTACT_SIDE_ACCEPT_MM
        and g["jaw_axis_alignment"] >= CONTACT_AXIS_ALIGNMENT_MIN
    )
    return best["q"], {
        **g,
        "bilateral_gap_score_mm": float(
            abs(g["fixed_pad_gap_mm"]) + abs(g["moving_pad_gap_mm"])
        ),
        "geometry_objective_score": best["geometry_score"],
        "joint_collision_aware_objective_score": best["score"],
        "optimizer_endpoint_collision_count": int(
            best["endpoint_collision"]["collision_count"]
        ),
        "optimizer_endpoint_collisions": best["endpoint_collision"]["collisions"],
        "optimizer_start_count": len(unique_starts),
        "optimizer_residual_policy": "smooth_asinh_no_flat_clip",
        "optimizer_objective_policy": "axis_bilateral_gap_first_then_object_footprint_overflow",
        "lateral_acceptance_policy": "within_object_projected_footprint_minus_pad_radius",
        "contact_geometry_feasible": feasible,
        "joint_delta_deg": np.rad2deg(best["q"] - seed_q).tolist(),
        "joint_delta_norm_rad": best["joint_delta_rad"],
        "optimizer_success": best["optimizer_success"],
        "optimizer_function_evaluations": best["nfev"],
        "closed_gripper_target_rad": float(closed_gripper_rad),
        "max_joint_delta_rad": float(max_delta_rad),
        "max_joint_delta_rad_by_joint": per_joint_delta.tolist(),
    }


def select_contact_candidate_frames(gap_rows, fallback_anchor):
    """Select a deterministic, time-diverse set of demonstrated contact frames."""
    eligible = [
        row for row in gap_rows
        if CONTACT_CANDIDATE_MIN_FRAME <= int(row["frame_index"]) <= CONTACT_CANDIDATE_MAX_FRAME
    ]
    require(bool(eligible), "NO_ELIGIBLE_CONTACT_CANDIDATE_FRAMES")
    ranked = sorted(
        eligible,
        key=lambda row: (
            float(row["bilateral_gap_score_mm"]),
            int(row["frame_index"]),
        ),
    )
    chosen = {int(row["frame_index"]) for row in ranked[:CONTACT_CANDIDATE_TOP_K]}
    # Add a small temporal neighborhood around the best raw-gap frame.
    for delta in (-12, -8, -4, 0, 4, 8, 12):
        frame = int(fallback_anchor) + delta
        if CONTACT_CANDIDATE_MIN_FRAME <= frame <= CONTACT_CANDIDATE_MAX_FRAME:
            chosen.add(frame)
    return sorted(chosen, key=lambda frame: (
        float(gap_rows[frame]["bilateral_gap_score_mm"]), frame
    ))


def collision_pair_kind(name1, name2):
    """Return a blocking collision class, or None for an allowed contact."""
    object_name = "b386_object_geom"
    if name1.startswith(COLLISION_BIN_PREFIX) or name2.startswith(COLLISION_BIN_PREFIX):
        return "BIN_WALL"
    if object_name in (name1, name2):
        other = name2 if name1 == object_name else name1
        if other not in COLLISION_ALLOWED_OBJECT_CONTACTS:
            return "NONPAD_OBJECT_CONTACT"
    return None


def endpoint_contact_is_blocking(name1, name2):
    """Only bin-wall contact blocks a closed-gripper endpoint candidate."""
    return bool(
        str(name1).startswith(COLLISION_BIN_PREFIX)
        or str(name2).startswith(COLLISION_BIN_PREFIX)
    )


def collision_report_at_q(m, d, qids, q5, gripper_q, object_gid):
    """Check endpoint for bin-wall collision; report object contacts as advisory.

    At a closed-gripper contact endpoint, collisions between the object and
    finger/jaw geometries are expected candidates, not automatically a reason
    to reject the pose. The pre-close trajectory gate remains strict and still
    rejects non-pad object contact before closure.
    """
    saved_qpos, saved_qvel = d.qpos.copy(), d.qvel.copy()
    blocking_pairs = []
    object_contact_pairs = []
    object_name = "b386_object_geom"
    try:
        d.qpos[qids[:5]] = np.asarray(q5, dtype=float)
        d.qpos[qids[5]] = float(gripper_q)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        for ci in range(d.ncon):
            c = d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
            if object_name in (n1, n2):
                other = n2 if n1 == object_name else n1
                if other not in COLLISION_ALLOWED_OBJECT_CONTACTS:
                    object_contact_pairs.append({
                        "geom1": n1, "geom2": n2,
                        "geom1_id": g1, "geom2_id": g2,
                        "kind": "ENDPOINT_OBJECT_CONTACT_ADVISORY",
                        "distance_mm": float(c.dist * 1000.0),
                    })
                continue
            kind = collision_pair_kind(n1, n2)
            if kind == "BIN_WALL":
                blocking_pairs.append({
                    "geom1": n1, "geom2": n2,
                    "geom1_id": g1, "geom2_id": g2,
                    "kind": kind, "distance_mm": float(c.dist * 1000.0),
                })
    finally:
        d.qpos[:] = saved_qpos
        d.qvel[:] = saved_qvel
        mujoco.mj_forward(m, d)
    return {
        "collision_count": len(blocking_pairs),
        "collisions": blocking_pairs,
        "object_contact_advisories": object_contact_pairs,
        "collision_free": len(blocking_pairs) == 0,
        "collision_policy": "BIN_WALL_BLOCKING_OBJECT_CONTACT_ADVISORY_AT_CLOSED_ENDPOINT",
    }


def preflight_registered_path(m, d, qids, q_targets, grip_targets, end_frame):
    """Check all pre-close frames; reject bin contact, non-pad object contact,
    and one-sided pad contact before the close command."""
    saved_qpos, saved_qvel = d.qpos.copy(), d.qvel.copy()
    collisions = []
    object_name = "b386_object_geom"
    fixed_name, moving_name = "fixed_jaw_sph_tip3", "moving_jaw_sph_tip3"
    end_frame = int(np.clip(end_frame, 0, len(q_targets) - 1))
    try:
        for frame in range(end_frame + 1):
            d.qpos[qids[:5]] = np.asarray(q_targets[frame], dtype=float)
            d.qpos[qids[5]] = float(grip_targets[frame])
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            pad_contacts = set()
            for ci in range(d.ncon):
                c = d.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
                n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
                object_pair = object_name in (n1, n2)
                other = n2 if n1 == object_name else n1
                if object_pair and other in (fixed_name, moving_name):
                    pad_contacts.add(other)
                kind = collision_pair_kind(n1, n2)
                if kind:
                    collisions.append({
                        "frame": frame, "geom1": n1, "geom2": n2,
                        "geom1_id": g1, "geom2_id": g2,
                        "distance_mm": float(c.dist * 1000.0),
                        "kind": kind,
                    })
            if len(pad_contacts) == 1:
                collisions.append({
                    "frame": frame, "geom1": sorted(pad_contacts)[0],
                    "geom2": object_name, "distance_mm": None,
                    "kind": "UNILATERAL_PRE_CLOSE_PAD_CONTACT",
                })
            # B390.6.19.10: continue scanning the entire path.
            # The optimizer needs all blocking contacts, not only the first.
    finally:
        d.qpos[:] = saved_qpos
        d.qvel[:] = saved_qvel
        mujoco.mj_forward(m, d)
    numeric_collisions = [
        item for item in collisions if item.get("distance_mm") is not None
    ]
    worst_collision = (
        min(numeric_collisions, key=lambda item: item["distance_mm"])
        if numeric_collisions else (collisions[0] if collisions else None)
    )
    return {
        "collision_free": len(collisions) == 0,
        "first_collision": collisions[0] if collisions else None,
        "worst_collision": worst_collision,
        "collisions": collisions,
        "collision_count": len(collisions),
        "checked_frames": end_frame + 1,
        "minimum_signed_clearance_mm": (
            float(worst_collision["distance_mm"])
            if worst_collision and worst_collision.get("distance_mm") is not None
            else (None if collisions else float("inf"))
        ),
    }




def _camera_wall_contact_at_pose(m, d, qids, q5, grip_q, camera_name):
    """Return the current camera/bin contact and outward normal at one pose."""
    d.qpos[qids[:5]] = np.asarray(q5, dtype=float)
    d.qpos[qids[5]] = float(grip_q)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    camera_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, camera_name)
    if camera_gid < 0:
        return None
    for ci in range(d.ncon):
        c = d.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
        if n1 == camera_name:
            wall_gid, wall_name = g2, n2
        elif n2 == camera_name:
            wall_gid, wall_name = g1, n1
        else:
            continue
        if not wall_name.startswith(COLLISION_BIN_PREFIX):
            continue
        normal = np.asarray(c.frame[:3], dtype=float).copy()
        radial = np.asarray(d.geom_xpos[camera_gid] - d.geom_xpos[wall_gid])
        if float(np.dot(normal, radial)) < 0.0:
            normal *= -1.0
        norm = float(np.linalg.norm(normal))
        if norm < 1e-10:
            continue
        return {
            "camera_gid": int(camera_gid), "wall_gid": int(wall_gid),
            "wall_name": wall_name, "normal_wall_to_camera": normal / norm,
            "distance_m": float(c.dist), "camera_body": int(m.geom_bodyid[camera_gid]),
            "camera_point": np.asarray(d.geom_xpos[camera_gid], dtype=float).copy(),
        }
    return None


def _jacobian_push_camera_from_wall(m, d, qids, q5, grip_q, camera_name,
                                    desired_clearance_m=0.006):
    """Damped-least-squares update that moves the camera geom away from the wall."""
    hit = _camera_wall_contact_at_pose(m, d, qids, q5, grip_q, camera_name)
    if hit is None:
        return np.asarray(q5, dtype=float).copy(), {
            "contact": False, "reason": "NO_CAMERA_BIN_CONTACT"
        }
    jac_fn = getattr(mujoco, "mj_jac", None)
    if jac_fn is None:
        return None, {"contact": True, "reason": "MUJOCO_MJ_JAC_UNAVAILABLE"}
    jacp = np.zeros((3, m.nv), dtype=float)
    jacr = np.zeros((3, m.nv), dtype=float)
    jac_fn(m, d, jacp, jacr, hit["camera_point"], hit["camera_body"])
    joint_ids = []
    for qadr in qids[:5]:
        matches = np.flatnonzero(np.asarray(m.jnt_qposadr) == int(qadr))
        if len(matches) != 1:
            return None, {"contact": True, "reason": "QPOS_TO_JOINT_MAPPING_FAILED"}
        joint_ids.append(int(matches[0]))
    dof_ids = np.asarray([int(m.jnt_dofadr[j]) for j in joint_ids], dtype=int)
    J = jacp[:, dof_ids]
    normal = hit["normal_wall_to_camera"]
    needed = max(0.0015, desired_clearance_m - hit["distance_m"])
    damping = 2.5e-4
    try:
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), normal * needed)
    except np.linalg.LinAlgError:
        return None, {"contact": True, "reason": "DLS_SOLVE_FAILED"}
    dq = np.clip(dq, -0.02, 0.02)
    updated = np.asarray(q5, dtype=float).copy() + dq
    for i, jid in enumerate(joint_ids):
        if bool(m.jnt_limited[jid]):
            lo, hi = map(float, m.jnt_range[jid])
            updated[i] = float(np.clip(updated[i], lo, hi))
    return updated, {
        "contact": True, "wall_geom": hit["wall_name"],
        "penetration_mm": hit["distance_m"] * 1000.0,
        "normal_wall_to_camera": normal.tolist(),
        "joint_delta_rad": dq.tolist(), "max_joint_step_rad": 0.02, "camera_body": hit["camera_body"],
    }




def _collect_framewise_collision_constraints(
    m, d, qids, q_targets, grip_targets, collisions,
    desired_clearance_mm=3.0,
):
    """Linearize every numeric blocking pair at its own trajectory frame.

    Each row acts only on that frame's five arm-joint variables. This is the
    key distinction from B390.6.19.13, which incorrectly shared one dq across
    all frames.
    """
    qjoint_ids = []
    for qadr in qids[:5]:
        matches = np.flatnonzero(np.asarray(m.jnt_qposadr) == int(qadr))
        if len(matches) != 1:
            return None, {"reason": "QPOS_TO_JOINT_MAPPING_FAILED"}
        qjoint_ids.append(int(matches[0]))
    dof_ids = np.asarray([int(m.jnt_dofadr[j]) for j in qjoint_ids], dtype=int)
    jac_fn = getattr(mujoco, "mj_jac", None)
    if jac_fn is None:
        return None, {"reason": "MUJOCO_MJ_JAC_UNAVAILABLE"}

    constraints = []
    saved_qpos, saved_qvel = d.qpos.copy(), d.qvel.copy()
    try:
        for item in collisions:
            if item.get("distance_mm") is None:
                return None, {
                    "reason": "NON_NUMERIC_HARD_GATE",
                    "collision": item,
                }
            frame = int(item["frame"])
            if frame <= 0 or frame >= len(q_targets) - 1:
                return None, {
                    "reason": "COLLISION_ON_FIXED_ENDPOINT",
                    "collision": item,
                }
            g1 = int(item["geom1_id"])
            g2 = int(item["geom2_id"])
            d.qpos[qids[:5]] = np.asarray(q_targets[frame], dtype=float)
            d.qpos[qids[5]] = float(grip_targets[frame])
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)

            contact = None
            for ci in range(d.ncon):
                c = d.contact[ci]
                if {int(c.geom1), int(c.geom2)} == {g1, g2}:
                    contact = c
                    break
            if contact is None:
                return None, {
                    "reason": "COLLISION_EVENT_NOT_REPRODUCED",
                    "collision": item,
                }

            # MuJoCo contact-frame x axis is oriented geom1 -> geom2.
            n12 = np.asarray(contact.frame[:3], dtype=float).copy()
            n12_norm = float(np.linalg.norm(n12))
            if n12_norm < 1e-10:
                return None, {
                    "reason": "CONTACT_NORMAL_DEGENERATE",
                    "collision": item,
                }
            n12 /= n12_norm

            pair_candidates = []
            point = np.asarray(contact.pos, dtype=float).copy()
            for moving_gid, obstacle_gid, outward_sign in (
                (g1, g2, -1.0),
                (g2, g1, 1.0),
            ):
                body = int(m.geom_bodyid[moving_gid])
                jacp = np.zeros((3, m.nv), dtype=float)
                jacr = np.zeros((3, m.nv), dtype=float)
                jac_fn(m, d, jacp, jacr, point, body)
                J = jacp[:, dof_ids]
                controllability = float(np.linalg.norm(J))
                pair_candidates.append((
                    controllability, moving_gid, obstacle_gid,
                    outward_sign, J,
                ))
            pair_candidates.sort(key=lambda row: row[0], reverse=True)
            controllability, moving_gid, obstacle_gid, sign, J = pair_candidates[0]
            if controllability < 1e-9:
                return None, {
                    "reason": "NO_CONTROLLABLE_ARM_SIDE",
                    "collision": item,
                }

            outward = sign * n12
            row_m_per_rad = outward @ J
            row_mm_per_rad = row_m_per_rad * 1000.0
            row_norm = float(np.linalg.norm(row_mm_per_rad))
            if row_norm < 1e-8:
                return None, {
                    "reason": "ZERO_NORMAL_JACOBIAN",
                    "collision": item,
                }

            current_gap_mm = float(contact.dist) * 1000.0
            required_mm = max(0.0, desired_clearance_mm - current_gap_mm)
            constraints.append({
                "frame": frame,
                "row_mm_per_rad": row_mm_per_rad,
                "required_mm": required_mm,
                "geom1_id": g1,
                "geom2_id": g2,
                "distance_mm": current_gap_mm,
                "moving_geom_id": int(moving_gid),
                "obstacle_geom_id": int(obstacle_gid),
                "controllability": controllability,
            })
    finally:
        d.qpos[:] = saved_qpos
        d.qvel[:] = saved_qvel
        mujoco.mj_forward(m, d)

    if not constraints:
        return None, {"reason": "NO_NUMERIC_COLLISION_CONSTRAINTS"}

    raw_constraint_count = len(constraints)
    dedup = {}
    for item in constraints:
        key = (
            int(item["frame"]),
            min(int(item["geom1_id"]), int(item["geom2_id"])),
            max(int(item["geom1_id"]), int(item["geom2_id"])),
        )
        previous = dedup.get(key)
        if previous is None or float(item["distance_mm"]) < float(previous["distance_mm"]):
            dedup[key] = item
    constraints = list(dedup.values())
    constraints.sort(key=lambda x: (
        int(x["frame"]), int(x["geom1_id"]), int(x["geom2_id"])
    ))
    return constraints, {
        "constraint_count": len(constraints),
        "raw_constraint_count_before_dedup": int(raw_constraint_count),
        "collision_frames": sorted({x["frame"] for x in constraints}),
        "constraints": [
            {k: v for k, v in x.items() if k != "row_mm_per_rad"}
            for x in constraints
        ],
    }




def _solve_framewise_trajectory_qp(
    constraints, frame_count, fixed_frames=(0,), max_step_rad=0.16,
    regularization=0.05, velocity_weight=2.0, acceleration_weight=8.0,
    joint_delta_bounds=None,
):
    """Feasibility-first framewise trajectory LP with hard clearance rows.

    Phase 1 uses HiGHS LP to find a feasible trajectory correction under a
    bounded per-frame trust region. The LP minimizes joint L1 motion plus
    temporal total variation. This avoids asking SLSQP to discover a feasible
    point from the infeasible zero vector (the .15 failure mode).
    Phase 2 optionally polishes the feasible point with SLSQP. If polishing
    fails, the already-feasible LP point is retained. Every candidate is still
    checked by the full MuJoCo path preflight by the caller.
    """
    from scipy.optimize import linprog, minimize, LinearConstraint

    T, J = int(frame_count), 5
    if T < 2 or not constraints:
        raise ValueError("EMPTY_OR_INVALID_FRAMEWISE_QP")
    n = T * J
    m = len(constraints)
    A = np.zeros((m, n), dtype=float)
    b = np.zeros(m, dtype=float)
    for i, item in enumerate(constraints):
        t = int(item["frame"])
        if not (0 <= t < T):
            raise ValueError(f"CONSTRAINT_FRAME_OUT_OF_RANGE: {t}")
        row = np.asarray(item["row_mm_per_rad"], dtype=float)
        if row.shape != (J,) or not np.isfinite(row).all():
            raise ValueError(f"INVALID_CONSTRAINT_ROW: {t}")
        norm = float(np.linalg.norm(row))
        if norm < 1e-10:
            raise ValueError(f"DEGENERATE_CONSTRAINT_ROW: {t}")
        A[i, t * J:(t + 1) * J] = row / norm
        b[i] = float(item["required_mm"]) / norm

    fixed = set(int(x) for x in fixed_frames)
    if joint_delta_bounds is not None:
        if len(joint_delta_bounds) != T:
            raise ValueError("JOINT_DELTA_BOUNDS_FRAME_COUNT_MISMATCH")
        if any(len(row) != J for row in joint_delta_bounds):
            raise ValueError("JOINT_DELTA_BOUNDS_JOINT_COUNT_MISMATCH")
        physical_bounds = [
            (float(pair[0]), float(pair[1]))
            for row in joint_delta_bounds for pair in row
        ]
        if any(
            (not np.isfinite(lo) and lo != -np.inf)
            or (not np.isfinite(hi) and hi != np.inf)
            or lo > hi
            for lo, hi in physical_bounds
        ):
            raise ValueError("INVALID_PHYSICAL_JOINT_DELTA_BOUNDS")
    else:
        physical_bounds = [(-np.inf, np.inf)] * n

    # LP variables:
    # [x, abs(x), abs(frame_delta), clearance_slack].
    # Slack is only a local-search aid if one frame's linearized clearance
    # cannot be met inside the trust region. It never relaxes final acceptance.
    nd = (T - 1) * J
    slack_start = 2 * n + nd
    nv = slack_start + m
    c = np.zeros(nv, dtype=float)
    c[n:2*n] = 1.0
    c[2*n:slack_start] = 0.15
    c[slack_start:] = 1.0e4

    Aub, bub = [], []
    # Clearance: A x + slack >= b  ->  -A x - slack <= -b.
    block = np.zeros((m, nv), dtype=float)
    block[:, :n] = -A
    block[:, slack_start:] = -np.eye(m)
    Aub.append(block)
    bub.append(-b)

    # |x| <= u
    eye = np.eye(n)
    block1 = np.zeros((n, nv), dtype=float)
    block1[:, :n] = eye
    block1[:, n:2*n] = -eye
    Aub.append(block1)
    bub.append(np.zeros(n))
    block2 = np.zeros((n, nv), dtype=float)
    block2[:, :n] = -eye
    block2[:, n:2*n] = -eye
    Aub.append(block2)
    bub.append(np.zeros(n))

    # |x[t+1] - x[t]| <= v for temporal total-variation regularization.
    D = np.zeros((nd, n), dtype=float)
    r = 0
    for t in range(T - 1):
        for j in range(J):
            D[r, (t + 1) * J + j] = 1.0
            D[r, t * J + j] = -1.0
            r += 1
    block3 = np.zeros((nd, nv), dtype=float)
    block3[:, :n] = D
    block3[:, 2*n:2*n + nd] = -np.eye(nd)
    Aub.append(block3)
    bub.append(np.zeros(nd))
    block4 = np.zeros((nd, nv), dtype=float)
    block4[:, :n] = -D
    block4[:, 2*n:2*n + nd] = -np.eye(nd)
    Aub.append(block4)
    bub.append(np.zeros(nd))

    A_ub = np.vstack(Aub)
    b_ub = np.concatenate(bub)

    # Try the smallest trust region first; expand only when the hard
    # linearized constraints prove infeasible at the smaller radius.
    trust_schedule = sorted(set([
        min(0.04, max_step_rad),
        min(0.08, max_step_rad),
        min(0.12, max_step_rad),
        max_step_rad,
    ]))
    lp_result = None
    chosen_trust = None
    best_slack_sum = float("inf")
    lp_attempts = []
    for trust in trust_schedule:
        bounds = []
        for t in range(T):
            for j in range(J):
                lo_phys, hi_phys = physical_bounds[t * J + j]
                lo = max(-trust, lo_phys)
                hi = min(trust, hi_phys)
                if t in fixed:
                    lo = hi = 0.0
                bounds.append((lo, hi) if lo <= hi else (1.0, 0.0))
        bounds.extend([(0.0, None)] * (n + nd + m))
        candidate = linprog(
            c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs",
            options={"presolve": True},
        )
        candidate_slack_sum = (
            float(np.sum(candidate.x[slack_start:]))
            if candidate.success else float("inf")
        )
        lp_attempts.append({
            "trust_region_rad": float(trust),
            "success": bool(candidate.success),
            "status": int(candidate.status),
            "message": str(candidate.message),
            "slack_l1": candidate_slack_sum,
        })
        if candidate.success and candidate_slack_sum < best_slack_sum - 1e-10:
            lp_result = candidate
            chosen_trust = trust
            best_slack_sum = candidate_slack_sum
        # Stop early only when every linearized clearance row is feasible.
        if candidate.success and float(
            np.max(candidate.x[slack_start:])
        ) <= 1e-8:
            lp_result = candidate
            chosen_trust = trust
            best_slack_sum = candidate_slack_sum
            break

    if lp_result is None:
        # B39061917_1_LP_FAILURE_PERSISTENCE
        # Preserve the exact LP matrices before returning an infeasible result.
        from pathlib import Path
        import json

        source_file = globals().get("__file__")

        if source_file:
            diag_root = Path(source_file).resolve().parent
        else:
            # AST-based unit tests do not define __file__.
            import tempfile
            diag_root = Path(tempfile.gettempdir()) / "b39061917_test"

        diag_dir = diag_root / "failure_diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)

        diag_index = len(list(diag_dir.glob("lp_infeasible_*.json")))
        diag_stem = f"lp_infeasible_{diag_index:03d}"

        bounds_lower = np.asarray([
            np.nan if lo is None else float(lo)
            for lo, hi in bounds
        ])
        bounds_upper = np.asarray([
            np.nan if hi is None else float(hi)
            for lo, hi in bounds
        ])

        np.savez_compressed(
            diag_dir / f"{diag_stem}.npz",
            A=A,
            b=b,
            A_ub=A_ub,
            b_ub=b_ub,
            c=c,
            bounds_lower=bounds_lower,
            bounds_upper=bounds_upper,
        )

        def _diag_json_default(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            return repr(value)

        diag_payload = {
            "version": "B39061920_JOINT_LIMIT_AWARE_MINIMUM_SLACK_SEARCH_LP",
            "solver": "HIGHS_L1_TV_FEASIBILITY_LP",
            "frame_count": T,
            "joint_count": J,
            "constraint_count": m,
            "variable_count": nv,
            "fixed_frames": sorted(fixed),
            "trust_schedule": trust_schedule,
            "lp_attempts": lp_attempts,
            "constraint_records": constraints,
            "matrix_shapes": {
                "A": list(A.shape),
                "b": list(b.shape),
                "A_ub": list(A_ub.shape),
                "b_ub": list(b_ub.shape),
                "c": list(c.shape),
            },
            "matrix_file": f"{diag_stem}.npz",
            "failure_status": int(lp_attempts[-1]["status"]),
            "failure_message": str(lp_attempts[-1]["message"]),
        }

        (diag_dir / f"{diag_stem}.json").write_text(
            json.dumps(
                diag_payload,
                indent=2,
                ensure_ascii=False,
                default=_diag_json_default,
            ),
            encoding="utf-8",
        )

        return np.zeros((T, J), dtype=float), {
            "solver_success": False,
            "solver_status": int(lp_attempts[-1]["status"]),
            "solver_message": str(lp_attempts[-1]["message"]),
            "constraint_count": int(m),
            "hard_constraints_feasible": False,
            "solver": "HIGHS_L1_TV_FEASIBILITY_LP",
            "trust_region_attempts": lp_attempts,
            "max_predicted_deficit_mm_normalized": None,
        }

    x_lp = np.asarray(lp_result.x[:n], dtype=float)
    lp_slack = np.asarray(lp_result.x[slack_start:], dtype=float)
    lp_predicted = A @ x_lp
    lp_deficit = np.maximum(0.0, b - lp_predicted)
    lp_max_deficit = float(np.max(lp_deficit)) if len(lp_deficit) else 0.0

    # If a linearized row cannot be fully satisfied within the trust region,
    # return the minimum-slack correction as a search proposal. The caller
    # replays the entire path in MuJoCo and accepts only measured improvement.
    if lp_max_deficit > 1e-7:
        delta = x_lp.reshape(T, J)
        max_delta = float(np.max(np.abs(delta))) if delta.size else 0.0
        return delta, {
            "solver_success": False,
            "solver_status": int(lp_result.status),
            "solver_message": "MINIMUM_SLACK_SEARCH_STEP; FULL_MUJOCO_PREFLIGHT_REQUIRED",
            "constraint_count": int(m),
            "hard_constraints_feasible": False,
            "search_step_available": bool(max_delta > 1e-7),
            "solver": "HIGHS_MINIMUM_SLACK_L1_TV_SEARCH_LP",
            "trust_region_attempts": lp_attempts,
            "lp_trust_region_rad": float(chosen_trust),
            "max_predicted_deficit_mm_normalized": lp_max_deficit,
            "lp_slack_l1": float(np.sum(lp_slack)),
            "lp_slack_max": float(np.max(lp_slack)) if lp_slack.size else 0.0,
            "rms_joint_delta_rad": float(np.sqrt(np.mean(delta * delta))),
            "max_joint_delta_rad": max_delta,
        }

    # SLSQP starts from a point already satisfying every hard inequality.
    def objective_and_gradient(flat):
        x = np.asarray(flat, dtype=float).reshape(T, J)
        grad = regularization * x
        value = 0.5 * regularization * float(np.sum(x * x))
        if T > 1 and velocity_weight:
            d1 = np.diff(x, axis=0)
            value += 0.5 * velocity_weight * float(np.sum(d1 * d1))
            grad[:-1] -= velocity_weight * d1
            grad[1:] += velocity_weight * d1
        if T > 2 and acceleration_weight:
            d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
            value += 0.5 * acceleration_weight * float(np.sum(d2 * d2))
            grad[:-2] += acceleration_weight * d2
            grad[1:-1] -= 2.0 * acceleration_weight * d2
            grad[2:] += acceleration_weight * d2
        return value, grad.reshape(-1)

    linear = LinearConstraint(A, b, np.full_like(b, np.inf))
    bounds_x = []
    for t in range(T):
        for j in range(J):
            lo_phys, hi_phys = physical_bounds[t * J + j]
            lo = max(-chosen_trust, lo_phys)
            hi = min(chosen_trust, hi_phys)
            if t in fixed:
                lo = hi = 0.0
            bounds_x.append((lo, hi))
    polished = minimize(
        objective_and_gradient, x_lp, method="SLSQP", jac=True,
        bounds=bounds_x, constraints=[linear],
        options={"maxiter": 1200, "ftol": 1e-10, "disp": False},
    )
    x_polished = np.asarray(polished.x, dtype=float)
    pred_polished = A @ x_polished
    deficit_polished = float(np.max(np.maximum(0.0, b - pred_polished)))
    polish_ok = bool(polished.success and deficit_polished <= 1e-7)
    x_final = x_polished if polish_ok else x_lp
    predicted = A @ x_final
    residual = np.maximum(0.0, b - predicted)
    max_deficit = float(np.max(residual)) if len(residual) else 0.0
    feasible = bool(max_deficit <= 1e-7)
    delta = x_final.reshape(T, J)
    return delta, {
        "solver_success": feasible,
        "solver_status": int(polished.status) if polish_ok else int(lp_result.status),
        "solver_message": (
            str(polished.message) if polish_ok
            else "FEASIBLE_LP_POINT_RETAINED; " + str(polished.message)
        ),
        "iterations": int(getattr(polished, "nit", 0)),
        "objective": float(polished.fun) if polish_ok else float(lp_result.fun),
        "constraint_count": int(m),
        "max_predicted_deficit_mm_normalized": max_deficit,
        "rms_joint_delta_rad": float(np.sqrt(np.mean(delta * delta))),
        "max_joint_delta_rad": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "hard_constraints_feasible": feasible,
        "solver": "HIGHS_L1_TV_FEASIBILITY_LP_PLUS_SLSQP_POLISH",
        "lp_success": True,
        "lp_objective": float(lp_result.fun),
        "lp_trust_region_rad": float(chosen_trust),
        "lp_trust_region_attempts": lp_attempts,
        "slsqp_polish_success": polish_ok,
        "slsqp_polish_status": int(polished.status),
        "slsqp_polish_message": str(polished.message),
        "slsqp_polish_max_deficit": deficit_polished,
    }

def _jacobian_push_for_blocking_pair(
    m, d, qids, q5, grip_q, geom1_name, geom2_name,
    desired_clearance_m=0.003, geom1_id=None, geom2_id=None,
):
    """Move the articulated member of a blocking pair away from its obstacle.

    Supports camera/bin-wall and robot-link/object contacts. The collision
    remains blocking; this routine changes only the candidate joint posture.
    """
    d.qpos[qids[:5]] = np.asarray(q5, dtype=float)
    d.qpos[qids[5]] = float(grip_q)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    gid1 = (
        int(geom1_id) if geom1_id is not None
        else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, str(geom1_name))
    )
    gid2 = (
        int(geom2_id) if geom2_id is not None
        else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, str(geom2_name))
    )
    if gid1 < 0 or gid2 < 0:
        return None, {"contact": False, "reason": "GEOMETRY_ID_NOT_FOUND"}

    contact = None
    for ci in range(d.ncon):
        c = d.contact[ci]
        pair = {int(c.geom1), int(c.geom2)}
        if pair == {gid1, gid2}:
            contact = c
            break
    if contact is None:
        return np.asarray(q5, dtype=float).copy(), {
            "contact": False, "reason": "TARGET_PAIR_NOT_IN_CONTACT",
            "geom1": geom1_name, "geom2": geom2_name,
        }

    body1 = int(m.geom_bodyid[gid1])
    body2 = int(m.geom_bodyid[gid2])
    jac_fn = getattr(mujoco, "mj_jac", None)
    if jac_fn is None:
        return None, {"contact": True, "reason": "MUJOCO_MJ_JAC_UNAVAILABLE"}

    # Evaluate the translational Jacobian for both sides, then move the
    # articulated side with the stronger controllable Jacobian. Static bin
    # geometry naturally has a zero Jacobian and is never selected.
    qjoint_ids = []
    for qadr in qids[:5]:
        matches = np.flatnonzero(np.asarray(m.jnt_qposadr) == int(qadr))
        if len(matches) != 1:
            return None, {"contact": True, "reason": "QPOS_TO_JOINT_MAPPING_FAILED"}
        qjoint_ids.append(int(matches[0]))
    dof_ids = np.asarray([int(m.jnt_dofadr[j]) for j in qjoint_ids], dtype=int)

    point = np.asarray(contact.pos, dtype=float).copy()
    candidates = []
    for moving_gid, obstacle_gid in ((gid1, gid2), (gid2, gid1)):
        moving_body = int(m.geom_bodyid[moving_gid])
        jacp = np.zeros((3, m.nv), dtype=float)
        jacr = np.zeros((3, m.nv), dtype=float)
        jac_fn(m, d, jacp, jacr, point, moving_body)
        J = jacp[:, dof_ids]
        controllability = float(np.linalg.norm(J))
        moving_name = mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, moving_gid
        ) or f"geom_{moving_gid}"
        obstacle_name = mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, obstacle_gid
        ) or f"geom_{obstacle_gid}"
        candidates.append((
            controllability, moving_gid, obstacle_gid, moving_body,
            moving_name, obstacle_name, J,
        ))

    candidates.sort(key=lambda row: row[0], reverse=True)
    controllability, moving_gid, obstacle_gid, moving_body, moving_name, obstacle_name, J = candidates[0]
    if controllability < 1e-9:
        return None, {
            "contact": True, "reason": "NO_CONTROLLABLE_BODY_IN_COLLISION_PAIR",
            "geom1": geom1_name, "geom2": geom2_name,
        }

    # Direction from obstacle center toward the articulated geometry.
    normal = (
        np.asarray(d.geom_xpos[moving_gid], dtype=float)
        - np.asarray(d.geom_xpos[obstacle_gid], dtype=float)
    )
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        normal = np.asarray(contact.frame[:3], dtype=float).copy()
        norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        return None, {"contact": True, "reason": "CONTACT_NORMAL_DEGENERATE"}
    normal /= norm

    distance_m = float(contact.dist)
    needed = max(0.001, desired_clearance_m - distance_m)
    damping = 5e-4
    try:
        dq = J.T @ np.linalg.solve(
            J @ J.T + damping * np.eye(3),
            normal * needed,
        )
    except np.linalg.LinAlgError:
        return None, {"contact": True, "reason": "DLS_SOLVE_FAILED"}

    dq = np.clip(dq, -0.02, 0.02)
    updated = np.asarray(q5, dtype=float).copy() + dq
    for i, jid in enumerate(qjoint_ids):
        if bool(m.jnt_limited[jid]):
            lo, hi = map(float, m.jnt_range[jid])
            updated[i] = float(np.clip(updated[i], lo, hi))

    return updated, {
        "contact": True,
        "moving_geom": moving_name,
        "obstacle_geom": obstacle_name,
        "distance_mm": distance_m * 1000.0,
        "normal_obstacle_to_moving": normal.tolist(),
        "joint_delta_rad": dq.tolist(),
        "max_joint_step_rad": 0.02,
        "controllability": controllability,
    }


def _blocking_pair_is_present(
    m, d, geom1_name, geom2_name, geom1_id=None, geom2_id=None
):
    gid1 = (
        int(geom1_id) if geom1_id is not None
        else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, str(geom1_name))
    )
    gid2 = (
        int(geom2_id) if geom2_id is not None
        else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, str(geom2_name))
    )
    if gid1 < 0 or gid2 < 0:
        return False
    target = {gid1, gid2}
    return any(
        {int(d.contact[i].geom1), int(d.contact[i].geom2)} == target
        for i in range(d.ncon)
    )

def _preflight_clearance_score(result, desired_clearance_mm=3.0):
    """Score every distinct collision pair across the complete trajectory."""

    if result.get("collision_free"):
        return float("inf")

    collisions = result.get("collisions") or []

    if not collisions:
        hit = result.get("first_collision") or {}
        collisions = [hit] if hit else []

    if not collisions:
        return float("-inf")

    unique = {}

    for hit in collisions:
        distance = hit.get("distance_mm")

        if distance is None:
            return float("-inf")

        distance = float(distance)

        if not __import__("math").isfinite(distance):
            return float("-inf")

        frame = int(hit.get("frame", -1))
        g1 = hit.get("geom1_id")
        g2 = hit.get("geom2_id")

        if g1 is not None and g2 is not None:
            pair = ("ID",) + tuple(sorted((int(g1), int(g2))))
        else:
            pair = ("NAME",) + tuple(sorted((
                str(hit.get("geom1", "")),
                str(hit.get("geom2", "")),
            )))

        key = (frame, pair)

        previous = unique.get(key)

        if previous is None or distance < previous:
            unique[key] = distance

    total_deficit = sum(
        max(0.0, float(desired_clearance_mm) - distance)
        for distance in unique.values()
    )

    return -float(total_deficit)



def _select_worst_collision_per_frame(constraints):
    """Keep the most penetrating blocking pair at each frame for linearization.

    The full MuJoCo preflight still checks every pair. This reduction only
    avoids contradictory first-order rows at one frame; after the worst pair
    improves, the next preflight exposes the next pair for the next iteration.
    """
    worst = {}
    for item in constraints:
        frame = int(item["frame"])
        previous = worst.get(frame)
        if previous is None or float(item["distance_mm"]) < float(previous["distance_mm"]):
            worst[frame] = item
    return [
        worst[frame]
        for frame in sorted(worst)
    ]


def repair_registered_approach_path(
    m, d, qids, q_targets, grip_targets, end_frame, anchor_frame
):
    """Framewise trajectory-level collision repair with strict re-preflight."""
    base = np.asarray(q_targets, dtype=float).copy()
    candidate = base.copy()
    end_frame = int(np.clip(end_frame, 1, len(base) - 1))
    anchor_frame = int(np.clip(anchor_frame, 1, len(base) - 1))
    end_frame = min(end_frame, anchor_frame - 1)
    # B390.6.19.16.1:
    # Keep the true contact anchor fixed, not the last
    # pre-close collision-check frame.
    # Frames 1..end_frame remain optimizable.
    path_end = anchor_frame

    current = preflight_registered_path(
        m, d, qids, candidate, grip_targets, end_frame
    )
    if current["collision_free"]:
        return candidate, {
            "attempts": 0, "success": True, "preflight": current,
            "policy": "framewise_all_pair_minimum_slack_sequential_qp",
        }

    if any(x.get("distance_mm") is None for x in current.get("collisions", [])):
        return None, {
            "attempts": 0, "success": False,
            "reason": "NON_NUMERIC_HARD_GATE_PRESERVED",
            "first_collision": current.get("first_collision"),
            "policy": "framewise_all_pair_minimum_slack_sequential_qp",
        }

    attempts = 0
    update_log = []
    current_score = _preflight_clearance_score(current)

    for iteration in range(16):
        constraints, constraint_meta = _collect_framewise_collision_constraints(
            m, d, qids, candidate, grip_targets,
            current.get("collisions", []),
            desired_clearance_mm=3.0,
        )
        if constraints is None:
            return None, {
                "attempts": attempts, "success": False,
                "reason": "FRAMEWISE_CONSTRAINT_BUILD_FAILED",
                "constraint_diagnostics": constraint_meta,
                "first_collision": current.get("first_collision"),
                "policy": "framewise_all_pair_minimum_slack_sequential_qp",
            }

        # B390.6.19.19: retain EVERY distinct blocking geom-pair row.
        # The framewise LP already has nonnegative clearance-slack variables
        # and minimizes their L1 sum with a high penalty. Therefore opposing
        # same-frame constraints do not make the LP infeasible: the LP returns
        # the minimum-slack compromise instead of silently discarding all but
        # one pair. The nonlinear MuJoCo preflight remains the final hard gate.
        constraint_meta["linearized_rows_before_per_frame_reduction"] = int(
            len(constraints)
        )
        constraint_meta["linearized_rows_used"] = int(len(constraints))
        constraint_meta["linearization_policy"] = "all_distinct_blocking_pairs_minimum_slack"

        # B390.6.19.20: intersect every per-frame LP trust region with
        # the robot's physical joint-position limits BEFORE solving. The
        # previous version solved in unconstrained joint space, then rejected
        # every line-search candidate in the post-hoc joint-limit check. That
        # produced attempts=0 and an empty trial_diagnostics list.
        physical_delta_bounds = []
        for frame_index in range(path_end + 1):
            frame_bounds = []
            for joint_index, qadr in enumerate(qids[:5]):
                matches = np.flatnonzero(
                    np.asarray(m.jnt_qposadr) == int(qadr)
                )
                if len(matches) != 1:
                    raise RuntimeError(
                        f"JOINT_LIMIT_MAPPING_FAILED: qadr={qadr}"
                    )
                jid = int(matches[0])
                q_value = float(candidate[frame_index, joint_index])
                if bool(m.jnt_limited[jid]):
                    q_lo, q_hi = map(float, m.jnt_range[jid])
                    frame_bounds.append((
                        q_lo - q_value,
                        q_hi - q_value,
                    ))
                else:
                    frame_bounds.append((-np.inf, np.inf))
            physical_delta_bounds.append(frame_bounds)

        delta, solver_meta = _solve_framewise_trajectory_qp(
            constraints,
            frame_count=path_end + 1,
            fixed_frames=(0, path_end),
            max_step_rad=0.16,
            joint_delta_bounds=physical_delta_bounds,
        )
        if (
            not solver_meta.get("hard_constraints_feasible", False)
            and not solver_meta.get("search_step_available", False)
        ):
            return None, {
                "attempts": attempts, "success": False,
                "reason": "LINEARIZED_CLEARANCE_CONSTRAINTS_INFEASIBLE",
                "solver": solver_meta,
                "constraint_diagnostics": constraint_meta,
                "first_collision": current.get("first_collision"),
                "policy": "framewise_all_pair_minimum_slack_sequential_qp",
            }
        if solver_meta["max_joint_delta_rad"] < 1e-7:
            return None, {
                "attempts": attempts, "success": False,
                "reason": "FRAMEWISE_QP_STALLED",
                "solver": solver_meta,
                "constraint_diagnostics": constraint_meta,
                "policy": "framewise_all_pair_minimum_slack_sequential_qp",
            }

        best_trial, best_result, best_score, best_scale = (
            None, current, current_score, None
        )
        trial_diagnostics = []
        joint_limit_rejections = []
        for scale in (1.0, 0.75, 0.5, 0.25, 0.125):
            trial = candidate.copy()
            trial[:path_end + 1] += scale * delta
            trial[0] = base[0]
            trial[path_end] = base[path_end]
            trial[path_end + 1:] = base[path_end + 1:]

            # Hard physical joint limits before expensive MuJoCo preflight.
            in_limits = True
            for joint_index, qadr in enumerate(qids[:5]):
                matches = np.flatnonzero(
                    np.asarray(m.jnt_qposadr) == int(qadr)
                )
                if len(matches) != 1:
                    in_limits = False
                    break
                jid = int(matches[0])
                if bool(m.jnt_limited[jid]):
                    lo, hi = map(float, m.jnt_range[jid])
                    vals = trial[:end_frame + 1, joint_index]
                    if np.any(vals < lo - 1e-8) or np.any(vals > hi + 1e-8):
                        in_limits = False
                        break
            if not in_limits:
                joint_limit_rejections.append({
                    "scale": float(scale),
                    "reason": "POST_SOLVE_JOINT_LIMIT_REJECTION",
                })
                continue

            attempts += 1
            result = preflight_registered_path(
                m, d, qids, trial, grip_targets, end_frame
            )
            score = _preflight_clearance_score(result)
            trial_diagnostics.append({
                "scale": float(scale),
                "score": float(score) if np.isfinite(score) else str(score),
                "collision_count": int(result["collision_count"]),
                "first_collision": result.get("first_collision"),
                "worst_collision": result.get("worst_collision"),
                "minimum_signed_clearance_mm": result.get(
                    "minimum_signed_clearance_mm"
                ),
            })
            if result["collision_free"]:
                return trial, {
                    "attempts": attempts, "success": True,
                    "iterations": iteration + 1,
                    "scale": scale,
                    "solver": solver_meta,
                    "constraint_diagnostics": constraint_meta,
                    "updates": update_log,
                    "preflight": result,
                    "policy": "framewise_all_pair_minimum_slack_sequential_qp",
                }
            if score > best_score + 1e-6:
                best_trial, best_result, best_score = trial, result, score
                best_scale = scale

        if best_trial is None:
            return None, {
                "attempts": attempts, "success": False,
                "reason": "NO_FRAMEWISE_PATH_IMPROVEMENT",
                "updates": update_log,
                "solver": solver_meta,
                "constraint_diagnostics": constraint_meta,
                "trial_diagnostics": trial_diagnostics,
                "joint_limit_rejections": joint_limit_rejections,
                "current_score": (
                    float(current_score) if np.isfinite(current_score)
                    else str(current_score)
                ),
                "first_collision": current.get("first_collision"),
                "worst_collision": current.get("worst_collision"),
                "policy": "framewise_all_pair_minimum_slack_sequential_qp",
            }

        candidate = best_trial
        current = best_result
        current_score = best_score
        update_log.append({
            "iteration": iteration,
            "scale": best_scale,
            "remaining_collision_count": int(current["collision_count"]),
            "clearance_score_mm": float(current_score),
            "solver": solver_meta,
        })

    final_result = preflight_registered_path(
        m, d, qids, candidate, grip_targets, end_frame
    )
    if final_result["collision_free"]:
        return candidate, {
            "attempts": attempts, "success": True,
            "updates": update_log, "preflight": final_result,
            "policy": "framewise_all_pair_minimum_slack_sequential_qp",
        }
    return None, {
        "attempts": attempts, "success": False,
        "reason": "FRAMEWISE_OPTIMIZER_ITERATION_LIMIT",
        "updates": update_log,
        "final_collision": final_result.get("first_collision"),
        "policy": "framewise_all_pair_minimum_slack_sequential_qp",
    }


def contact_candidate_rank(meta, collision_meta, frame, fallback_anchor):
    """Rank candidates by hard feasibility and bilateral geometry before centering."""
    fixed_gap = float(meta["fixed_pad_gap_mm"])
    moving_gap = float(meta["moving_pad_gap_mm"])
    side_fixed = abs(float(meta["fixed_side_error_mm"]))
    side_moving = abs(float(meta["moving_side_error_mm"]))
    axis = float(meta["jaw_axis_alignment"])
    lateral = float(meta["lateral_center_error_mm"])
    lateral_usable = float(meta["lateral_usable_radius_mm"])
    # Continuous violation scores keep ordering useful when no candidate passes.
    gap_violation = (
        max(0.0, abs(fixed_gap) - CONTACT_GAP_ACCEPT_MM)
        + max(0.0, abs(moving_gap) - CONTACT_GAP_ACCEPT_MM)
    )
    side_violation = (
        max(0.0, side_fixed - CONTACT_SIDE_ACCEPT_MM)
        + max(0.0, side_moving - CONTACT_SIDE_ACCEPT_MM)
    )
    axis_violation = max(0.0, CONTACT_AXIS_ALIGNMENT_MIN - axis)
    return (
        int(collision_meta["collision_count"]),
        0 if bool(meta["contact_geometry_feasible"]) else 1,
        0 if bool(meta["straddle_valid"]) else 1,
        axis_violation,
        gap_violation,
        side_violation,
        max(0.0, lateral - lateral_usable),
        float(meta["geometry_objective_score"]),
        float(meta["joint_delta_norm_rad"]),
        abs(int(frame) - int(fallback_anchor)),
    )


def search_contact_anchor(
    m, d, qids, jids, fixed_pad_gid, moving_pad_gid, object_gid,
    action_q, gap_rows, fallback_anchor, closed_gripper_rad, episode_id,
):
    """Optimize multiple candidate frames; select a geometrically valid grasp."""
    candidates = select_contact_candidate_frames(gap_rows, fallback_anchor)
    best = None
    candidate_log = []
    for frame in candidates:
        seed_q = np.asarray(action_q[frame, :5], dtype=float)
        q_candidate, meta = optimize_pad_contact(
            m, d, qids, jids, fixed_pad_gid, moving_pad_gid, object_gid,
            seed_q, closed_gripper_rad,
        )
        # Collision-free endpoint takes priority over geometric score.
        collision_meta = collision_report_at_q(
            m, d, qids, q_candidate, closed_gripper_rad, object_gid
        )
        meta["endpoint_collision_check"] = collision_meta
        rank = contact_candidate_rank(
            meta, collision_meta, frame, fallback_anchor
        )
        candidate_log.append({
            "frame": int(frame),
            "rank": list(rank),
            "contact_geometry_feasible": bool(meta["contact_geometry_feasible"]),
            "fixed_gap_mm": float(meta["fixed_pad_gap_mm"]),
            "moving_gap_mm": float(meta["moving_pad_gap_mm"]),
            "lateral_center_error_mm": float(meta["lateral_center_error_mm"]),
            "lateral_support_radius_mm": float(meta["lateral_support_radius_mm"]),
            "lateral_usable_radius_mm": float(meta["lateral_usable_radius_mm"]),
            "lateral_footprint_valid": bool(meta["lateral_footprint_valid"]),
            "jaw_axis_alignment": float(meta["jaw_axis_alignment"]),
            "straddle_valid": bool(meta["straddle_valid"]),
            "objective_score": float(meta["geometry_objective_score"]),
            "endpoint_collision_count": int(collision_meta["collision_count"]),
            "endpoint_collision_free": bool(collision_meta["collision_free"]),
            "blocking_geom_pairs": [
                {
                    "geom1": c["geom1"],
                    "geom2": c["geom2"],
                    "distance_mm": c["distance_mm"],
                }
                for c in collision_meta["collisions"]
            ],
            "optimizer_start_count": int(meta.get("optimizer_start_count", 0)),
        })
        if best is None or rank < best["rank"]:
            best = {
                "rank": rank,
                "frame": int(frame),
                "q": q_candidate.copy(),
                "meta": dict(meta),
            }

    require(best is not None, f"EP{episode_id:02d}_NO_CONTACT_CANDIDATE")
    best["meta"]["selected_candidate_frame"] = best["frame"]
    best["meta"]["fallback_raw_gap_anchor_frame"] = int(fallback_anchor)
    best["meta"]["candidate_count"] = len(candidates)
    best["meta"]["candidate_results"] = candidate_log
    require(
        bool(best["meta"].get("contact_geometry_feasible", False)),
        f"EP{episode_id:02d}_NO_FEASIBLE_BILATERAL_CONTACT_POSE: "
        f"selected_frame={best['frame']} "
        f"gaps=({best['meta'].get('fixed_pad_gap_mm')},"
        f"{best['meta'].get('moving_pad_gap_mm')}) "
        f"lateral={best['meta'].get('lateral_center_error_mm')} "
        f"axis={best['meta'].get('jaw_axis_alignment')} "
        f"straddle={best['meta'].get('straddle_valid')} "
        f"candidate_results={candidate_log}",
    )
    require(
        best["meta"]["endpoint_collision_check"]["collision_free"],
        f"EP{episode_id:02d}_NO_COLLISION_FREE_CONTACT_POSE: "
        f"{best['meta']['endpoint_collision_check']['collisions']}",
    )
    best["meta"]["selection_policy"] = (
        "collision_free_endpoint_then_feasible_opposing_bilateral_contact_"
        "then_geometry_score_then_joint_delta"
    )
    print(
        f"EP{episode_id:02d} CONTACT_SEARCH: candidates={len(candidates)} "
        f"selected={best['frame']} feasible={best['meta']['contact_geometry_feasible']} "
        f"gaps=({best['meta']['fixed_pad_gap_mm']:.2f},"
        f"{best['meta']['moving_pad_gap_mm']:.2f})mm "
        f"lateral={best['meta']['lateral_center_error_mm']:.2f}mm "
        f"axis={best['meta']['jaw_axis_alignment']:.3f} "
        f"straddle={best['meta']['straddle_valid']}"
    )
    return best["q"], best["meta"], best["frame"]


def delayed_correction_alpha(frame, anchor_frame, window_frames):
    """ACT-preserving correction schedule: zero until final window, then smoothstep."""
    anchor_frame = int(anchor_frame)
    frame = int(frame)
    window_frames = max(1, int(window_frames))
    correction_start = max(0, anchor_frame - window_frames)
    if frame <= correction_start:
        return 0.0
    u = float(np.clip(
        (frame - correction_start) / max(1, anchor_frame - correction_start),
        0.0, 1.0,
    ))
    return float(u*u*u*(10.0 - 15.0*u + 6.0*u*u))


def preclose_contact_diagnostics(records, close_frame):
    """Measure unilateral pad contact and object disturbance before jaw closure."""
    if not records:
        raise RuntimeError("PRECLOSE_DIAGNOSTICS_RECORDS_EMPTY")
    close_frame = int(close_frame)
    p0 = np.asarray(records[0]["object_xyz"], dtype=float)
    unilateral_frames = []
    first_unilateral = None
    max_displacement = 0.0
    max_displacement_frame = 0
    for index, row in enumerate(records):
        if int(row.get("step", index)) >= close_frame:
            break
        fixed = bool(row.get("fixed_pad_contact", False))
        moving = bool(row.get("moving_pad_contact", False))
        if fixed != moving:
            unilateral_frames.append(index)
            if first_unilateral is None:
                first_unilateral = index
        p = np.asarray(row["object_xyz"], dtype=float)
        displacement = float(np.linalg.norm(p - p0) * 1000.0)
        if displacement > max_displacement:
            max_displacement = displacement
            max_displacement_frame = index
    return {
        "preclose_unilateral_contact_frames": len(unilateral_frames),
        "first_preclose_unilateral_contact_frame": first_unilateral,
        "preclose_max_object_displacement_mm": max_displacement,
        "preclose_max_displacement_frame": max_displacement_frame,
        "preclose_disturbance_within_2mm": bool(
            max_displacement <= PRE_CLOSE_MAX_OBJECT_DISPLACEMENT_MM
        ),
    }


def main():
    require(os.environ.get("ACTIVE_SCALE") == "0.0", "ACTIVE_SCALE_MUST_BE_0.0")
    os.environ.setdefault("B386_EXPECTED_HASH", EXPECTED_SCENE_HASH)
    require(SCENE.is_file(), f"SCENE_MISSING: {SCENE}")
    require(DATA.is_file(), f"DATA_MISSING: {DATA}")
    require(TEMPLATE.is_file(), f"TEMPLATE_MISSING: {TEMPLATE}")
    scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
    require(scene_hash == EXPECTED_SCENE_HASH, "SCENE_HASH_MISMATCH")

    sys.path.insert(0, str(ADAPTER_DIR.resolve()))
    from b379_act_sim_adapter import act_to_mujoco

    print("========== B390.5.3.6.19.18 WORST-PER-FRAME MINIMUM-SLACK TRAJECTORY REPAIR ==========")
    print("MUJOCO:", mujoco.__version__, "SCENE_HASH: PASS", "ACTIVE_SCALE=0.0")
    print("FIXED_OBJECT_OFFSET_LOCAL_MM:", OBJECT_OFFSET_MM.tolist())
    print("CARTESIAN_LIFT_MM:", CARTESIAN_LIFT_MM)
    print("CARTESIAN_LIFT_FRAMES:", CARTESIAN_LIFT_FRAMES)
    print("POST_LATCH_HOLD_FRAMES:", POST_LATCH_HOLD_FRAMES)

    table = pq.read_table(
        DATA,
        columns=["episode_index", "frame_index", "observation.state", "action"],
    )
    data = {ep: episode_data(table, ep) for ep in EPISODES}

    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    names = [
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper",
    ]
    jids = np.asarray([
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in names
    ], dtype=int)
    require(np.all(jids >= 0), "JOINTS_MISSING")
    qids = np.asarray([int(m.jnt_qposadr[j]) for j in jids], dtype=int)
    aids = np.asarray([
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in names
    ], dtype=int)
    require(np.all(aids >= 0), "ACTUATORS_MISSING")
    dofs = np.asarray([int(m.jnt_dofadr[j]) for j in jids[:5]], dtype=int)
    body_id = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper"))
    require(body_id >= 0, "GRIPPER_BODY_MISSING")

    object_gid = int(mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
    ))
    fixed_pad_gid = int(mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip3"
    ))
    moving_pad_gid = int(mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip3"
    ))
    require(min(object_gid, fixed_pad_gid, moving_pad_gid) >= 0,
            "CONTACT_GEOMETRY_MISSING")
    # Match the replay template's 3 mm spherical contact proxies exactly.
    for pad_gid, pad_name in (
        (fixed_pad_gid, "fixed_jaw_sph_tip3"),
        (moving_pad_gid, "moving_jaw_sph_tip3"),
    ):
        require(
            int(m.geom_type[pad_gid]) == int(mujoco.mjtGeom.mjGEOM_SPHERE),
            f"CONTACT_PAD_NOT_SPHERE: {pad_name}",
        )
        m.geom_size[pad_gid, 0] = 0.003
    object_body_id = int(m.geom_bodyid[object_gid])
    object_joint_id = int(m.body_jntadr[object_body_id])
    require(
        int(m.jnt_type[object_joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE),
        "OBJECT_FREE_JOINT_MISSING",
    )
    object_qposadr = int(m.jnt_qposadr[object_joint_id])

    # Convert every episode before preparing its exact replay initial state.
    state_q0, action_q, poses, gap_rows, anchor_frames = {}, {}, {}, {}, {}
    for ep in EPISODES:
        states, actions = data[ep]
        state_q0[ep] = np.asarray(act_to_mujoco(states[0], m), dtype=float)
        action_q[ep] = np.asarray([act_to_mujoco(a, m) for a in actions], dtype=float)
        require(
            state_q0[ep].shape == (6,) and action_q[ep].shape == (359, 6),
            f"EP{ep:02d}_CONVERSION_SHAPE",
        )

    def prepare_settled_scene(ep):
        """
        Reproduce the replay template's initial conditions exactly:
        reset -> episode initial robot state -> object-local offset ->
        100 MuJoCo settle steps. Contact optimization and FK must use the
        post-settle object pose, not the airborne pre-settle XML pose.
        """
        mujoco.mj_resetData(m, d)
        q0 = np.asarray(state_q0[ep], dtype=float)
        require(q0.shape == (6,) and np.isfinite(q0).all(),
                f"EP{ep:02d}_INITIAL_STATE_INVALID")

        d.qpos[qids] = q0
        d.qvel[:] = 0.0
        d.ctrl[aids] = q0

        object_quat = d.qpos[object_qposadr + 3:object_qposadr + 7].copy()
        qw, qv = float(object_quat[0]), object_quat[1:]
        offset_local_m = OBJECT_OFFSET_MM / 1000.0
        offset_world_m = offset_local_m + 2.0 * np.cross(
            qv, np.cross(qv, offset_local_m) + qw * offset_local_m
        )
        d.qpos[object_qposadr:object_qposadr + 3] += offset_world_m
        mujoco.mj_forward(m, d)

        for _ in range(100):
            mujoco.mj_step(m, d)

        settled = d.geom_xpos[object_gid].copy()
        require(np.isfinite(settled).all(), f"EP{ep:02d}_OBJECT_SETTLE_NONFINITE")
        return settled

    settled_positions = {}
    for ep in EPISODES:
        settled_positions[ep] = prepare_settled_scene(ep)
        poses[ep] = fk_poses(m, d, qids, body_id, action_q[ep])
        gap_rows[ep] = pad_object_gaps(
            m, d, qids, fixed_pad_gid, moving_pad_gid, object_gid, action_q[ep]
        )
        anchor_frames[ep] = int(min(
            gap_rows[ep], key=lambda row: row["bilateral_gap_score_mm"]
        )["frame_index"])

    settled_stack = np.asarray([settled_positions[ep] for ep in EPISODES], dtype=float)
    settled_spread_mm = float(
        np.max(np.linalg.norm(settled_stack - settled_stack[0], axis=1)) * 1000.0
    )
    require(
        settled_spread_mm <= 0.25,
        f"OBJECT_SETTLED_POSITION_NOT_SHARED: spread={settled_spread_mm:.3f}mm",
    )
    print("\\n========== SETTLED INITIAL OBJECT POSITIONS ==========")
    for ep in EPISODES:
        print(f"EP{ep:02d}: {np.round(settled_positions[ep], 6).tolist()}")
    print("MAX_SETTLED_POSITION_SPREAD_MM:", round(settled_spread_mm, 4))

    # Use B390.5.3.6.4 only for the established episode timing and baseline.
    require(PREVIOUS_SUMMARY.is_file(), f"PREVIOUS_SUMMARY_MISSING: {PREVIOUS_SUMMARY}")
    previous_summary = json.loads(PREVIOUS_SUMMARY.read_text(encoding="utf-8"))
    baseline = previous_summary["baseline"]
    previous_close_frames = {}
    previous_reports = {}
    settle_frames = {}
    anchor_frame_deltas = {}
    for ep in EPISODES:
        report_path = PREVIOUS_REGISTERED_DIR / f"EP{ep:02d}" / f"EP{ep:02d}.json"
        require(report_path.is_file(), f"PREVIOUS_EPISODE_REPORT_MISSING: {report_path}")
        prev_report = json.loads(report_path.read_text(encoding="utf-8"))
        previous_reports[ep] = prev_report
        previous_anchor = int(
            prev_report["trajectory_registration"]["episode_contact_anchor_frame"]
        )
        current_anchor = int(anchor_frames[ep])
        anchor_delta = current_anchor - previous_anchor
        anchor_frame_deltas[ep] = {
            "previous_anchor_frame": previous_anchor,
            "current_settled_scene_anchor_frame": current_anchor,
            "delta_frames": anchor_delta,
        }
        # The current anchor is recomputed from the exact settled MuJoCo scene
        # used by this run. A one-frame (or larger) difference from the older
        # registration report is diagnostic only; it must not abort replay.
        if anchor_delta != 0:
            print(
                f"ANCHOR_REFRESH_EP{ep:02d}: previous={previous_anchor} "
                f"current={current_anchor} delta={anchor_delta:+d} frames "
                "-> USING_CURRENT_SETTLED_SCENE_ANCHOR"
            )
        previous_close_frames[ep] = first_close_frame(prev_report, GRIPPER_CLOSE_GAP_MM)
        settle_frames[ep] = (
            int(anchor_frames[ep]) if ep == REFERENCE_EPISODE
            else min(int(anchor_frames[ep]) + SETTLE_HOLD_FRAMES, 358)
        )

    reference_latch_step = previous_reports[REFERENCE_EPISODE].get("gripper_latch_step")
    require(reference_latch_step is not None, "REFERENCE_LATCH_FRAME_MISSING")
    reference_latch_step = int(reference_latch_step)
    reference_latch_frame = reference_latch_step - 1
    reference_latch_target = previous_reports[REFERENCE_EPISODE].get(
        "gripper_latch_target_rad"
    )
    require(reference_latch_target is not None, "REFERENCE_LATCH_TARGET_MISSING")
    reference_latch_target = float(reference_latch_target)

    ref_anchor = int(anchor_frames[REFERENCE_EPISODE])
    ref_close_frame = int(previous_close_frames[REFERENCE_EPISODE])
    ref_settle_frame = ref_anchor
    reference_gripper = action_q[REFERENCE_EPISODE][:, 5].copy()
    ref_q0 = state_q0[REFERENCE_EPISODE].copy()

    run_episode, generated = patch_template()
    OUT.mkdir(parents=True, exist_ok=True)
    REGISTERED_DIR.mkdir(parents=True, exist_ok=True)
    (OUT / "B390_5_3_6_19_19_generated_replay_template.py").write_text(
        generated, encoding="utf-8"
    )

    print("\n========== RAW GAP ANCHORS (SEARCH SEEDS) ==========")
    for ep in EPISODES:
        row = gap_rows[ep][anchor_frames[ep]]
        print(
            f"EP{ep:02d}: FRAME={anchor_frames[ep]} "
            f"SOURCE_FIXED={row['fixed_pad_gap_mm']:.3f}mm "
            f"SOURCE_MOVING={row['moving_pad_gap_mm']:.3f}mm "
            f"SOURCE_SCORE={row['bilateral_gap_score_mm']:.3f}mm"
        )
    print("REFERENCE_CLOSE_FRAME:", ref_close_frame)
    print("REFERENCE_LATCH_FRAME:", reference_latch_frame)
    print("REFERENCE_LATCH_TARGET_RAD:", reference_latch_target)

    registered, ik_summary = {}, {}
    started = time.time()

    for ep in EPISODES:
        # Match the dynamic replay's post-settle state before contact optimization.
        prepare_settled_scene(ep)
        raw_gap_anchor = int(anchor_frames[ep])

        if ep == REFERENCE_EPISODE:
            # Do not alter the known-good EP37 baseline.
            anchor_frame = raw_gap_anchor
            p_anchor, R_anchor = poses[ep][anchor_frame]
            source_anchor_q = action_q[ep][anchor_frame, :5].copy()
            q_contact = source_anchor_q.copy()
            contact_meta = {
                "mode": "REFERENCE_ACT_PASSTHROUGH",
                "fixed_pad_gap_mm": gap_rows[ep][anchor_frame]["fixed_pad_gap_mm"],
                "moving_pad_gap_mm": gap_rows[ep][anchor_frame]["moving_pad_gap_mm"],
                "bilateral_gap_score_mm": gap_rows[ep][anchor_frame]["bilateral_gap_score_mm"],
                "contact_geometry_feasible": True,
                "selected_candidate_frame": anchor_frame,
            }
            q_targets = action_q[ep][:, :5].copy()
            diag = []
            solver_mode = "REFERENCE_ACT_PASSTHROUGH"
            approach_step_deg = np.asarray([], dtype=float)
        else:
            # Search multiple demonstrated frames. A single minimum-distance
            # frame from the open-gripper trajectory is not assumed to be the
            # best closed-gripper contact configuration.
            q_contact, contact_meta, anchor_frame = search_contact_anchor(
                m, d, qids, jids,
                fixed_pad_gid, moving_pad_gid, object_gid,
                action_q[ep], gap_rows[ep], raw_gap_anchor,
                reference_latch_target, ep,
            )
            anchor_frames[ep] = int(anchor_frame)
            settle_frames[ep] = min(
                int(anchor_frame) + SETTLE_HOLD_FRAMES, 358
            )
            p_anchor, R_anchor = poses[ep][anchor_frame]
            source_anchor_q = action_q[ep][anchor_frame, :5].copy()
            q_contact_full = np.concatenate((q_contact, [reference_latch_target]))
            saved_qpos, saved_qvel = d.qpos.copy(), d.qvel.copy()
            p_contact, R_contact = fk_poses(
                m, d, qids, body_id, q_contact_full.reshape(1, 6)
            )[0]
            d.qpos[:] = saved_qpos
            d.qvel[:] = saved_qvel
            mujoco.mj_forward(m, d)

            # Episode-specific correction: each demonstration keeps its own
            # contact configuration instead of being forced to EP37's joint pose.
            R_align = R_contact @ R_anchor.T
            p_align = p_contact - R_align @ p_anchor
            align_rotvec = rot_log(R_align)

            q_targets = np.zeros((359, 5), dtype=float)
            q_targets[0] = state_q0[ep][:5].copy()
            seed = state_q0[ep][:5].copy()
            diag = []

            # Solve the complete smooth approach, including the final contact
            # frame. No abrupt joint-space interpolation into the grasp pose.
            for k in range(1, anchor_frame + 1):
                # B390.6.17: do not spread the contact-pose correction over the
                # entire trajectory. Preserve the demonstrated ACT path until
                # the final approach window, then blend the correction smoothly.
                # This reduces early unilateral pad contact caused by a large,
                # slowly accumulating Cartesian registration offset.
                alpha = delayed_correction_alpha(
                    k, anchor_frame, APPROACH_CORRECTION_WINDOW_FRAMES
                )
                R_corr = rot_exp(alpha * align_rotvec)
                t_corr = alpha * p_align
                p_episode, R_episode = poses[ep][k]
                p_target = R_corr @ p_episode + t_corr
                R_target = R_corr @ R_episode

                q5, info = solve_ik(
                    m, d, qids, jids, dofs, body_id,
                    p_target, R_target, seed, action_q[ep][k, 5],
                )
                info["solver"] = "PER_EPISODE_PAD_CONTACT_CARTESIAN_IK"
                info["frame_index"] = int(k)
                diag.append(info)
                q_targets[k] = q5
                seed = q5

            # Exact per-episode optimized closed-gripper contact anchor.
            q_targets[anchor_frame] = q_contact
            q_targets[anchor_frame:] = q_contact
            approach_step_deg = np.rad2deg(np.max(np.abs(np.diff(
                q_targets[:anchor_frame + 1], axis=0
            )), axis=1))
            solver_mode = "PER_EPISODE_PAD_GAP_OPTIMIZATION_PLUS_FULL_CARTESIAN_APPROACH"

        require(
            q_targets.shape == (359, 5) and np.isfinite(q_targets).all(),
            f"EP{ep:02d}_IK_OUTPUT_INVALID",
        )

        settle_frame = int(settle_frames[ep])
        source_close_frame = int(previous_close_frames[ep])
        planned_latch_frame = int(
            settle_frame + (reference_latch_frame - ref_settle_frame)
        )
        require(planned_latch_frame < 359, f"EP{ep:02d}_PLANNED_LATCH_OUT_OF_RANGE")

        if ep != REFERENCE_EPISODE:
            q_targets[anchor_frame:planned_latch_frame + 1] = q_contact

        if ep == REFERENCE_EPISODE:
            gripper_targets = action_q[ep][:, 5].copy()
            target_close_frame = int(ref_close_frame)
            gripper_blend_start_frame = int(ref_close_frame)
        else:
            gripper_targets, target_close_frame, gripper_blend_start_frame = (
                reference_gripper_profile(
                    action_q[ep][:, 5],
                    reference_gripper,
                    settle_frame,
                    ref_settle_frame,
                    ref_close_frame,
                )
            )

        gripper_shift_frames = int(target_close_frame - source_close_frame)

        path_preflight = None
        approach_repair_meta = {"attempted": False, "success": True}
        if ep != REFERENCE_EPISODE:
            path_preflight = preflight_registered_path(
                m, d, qids, q_targets, gripper_targets, max(0, target_close_frame - 1)
            )
            approach_repair_meta = {
                "attempted": False,
                "success": bool(path_preflight["collision_free"]),
            }
            if not path_preflight["collision_free"]:
                repaired_targets, approach_repair_meta = repair_registered_approach_path(
                    m, d, qids, q_targets, gripper_targets,
                    max(0, target_close_frame - 1), anchor_frame
                )
                approach_repair_meta["attempted"] = True
                if repaired_targets is not None:
                    q_targets = repaired_targets
                    path_preflight = approach_repair_meta["preflight"]
                else:
                    # Persist the complete episode-level failure context.
                    # Use module-level Path and json imports.
                    diag_dir = (
                        Path(__file__).resolve().parent
                        / "failure_diagnostics"
                    )
                    diag_dir.mkdir(parents=True, exist_ok=True)

                    stem = f"EP{int(ep):02d}_approach_repair_failure"

                    np.savez_compressed(
                        diag_dir / f"{stem}.npz",
                        original_q_targets=np.asarray(q_targets),
                        gripper_targets=np.asarray(gripper_targets),
                    )

                    def _episode_diag_default(value):
                        if isinstance(value, np.ndarray):
                            return value.tolist()
                        if isinstance(value, np.generic):
                            return value.item()
                        return repr(value)

                    episode_failure = {
                        "version": "B39061917_1",
                        "episode": int(ep),
                        "failure_stage": "APPROACH_COLLISION_REPAIR",
                        "initial_preflight": path_preflight,
                        "repair_meta": approach_repair_meta,
                        "trajectory_file": f"{stem}.npz",
                        "active_scale": 0.0,
                    }

                    (diag_dir / f"{stem}.json").write_text(
                        json.dumps(
                            episode_failure,
                            indent=2,
                            ensure_ascii=False,
                            default=_episode_diag_default,
                        ),
                        encoding="utf-8",
                    )

            require(
                path_preflight["collision_free"],
                f"EP{ep:02d}_APPROACH_COLLISION_PREFLIGHT_FAILED: "
                f"{path_preflight['first_collision']} "
                f"REPAIR={approach_repair_meta}",
            )

        raw_target_range_exceedances = 0
        for k, jid in enumerate(jids[:5]):
            if bool(m.jnt_limited[jid]):
                # LIMIT_MARGIN is an IK solver buffer, not the physical joint
                # limit. The preserved measured q0 may legitimately sit at a
                # hard stop; only values outside the actual MuJoCo range count.
                lo = float(m.jnt_range[jid, 0])
                hi = float(m.jnt_range[jid, 1])
                raw_target_range_exceedances += int(np.count_nonzero(
                    (q_targets[:, k] < lo - 1e-8)
                    | (q_targets[:, k] > hi + 1e-8)
                ))
        ik_limit_violations = (
            0 if ep == REFERENCE_EPISODE else raw_target_range_exceedances
        )
        converged = sum(int(x["converged"]) for x in diag)
        clipped_frames = sum(int(x["joint_limit_clipped"]) for x in diag)
        if ep == REFERENCE_EPISODE:
            p95_pos = None
            p95_rot = None
        else:
            p95_pos = float(np.percentile(
                [x["position_error_mm"] for x in diag], 95
            )) if diag else 0.0
            p95_rot = float(np.percentile(
                [x["orientation_error_deg"] for x in diag], 95
            )) if diag else 0.0

        meta = {
            "mode": "multi_frame_opposing_bilateral_contact_geometry_optimization_and_cartesian_lift",
            "reference_episode": REFERENCE_EPISODE,
            "episode": ep,
            "end_effector_body": "gripper",
            "episode_contact_anchor_frame": anchor_frame,
            "reference_contact_anchor_frame": ref_anchor,
            "source_episode_contact_gaps_mm": gap_rows[ep][anchor_frame],
            "per_episode_optimized_contact": contact_meta,
            "contact_geometry_feasible": bool(contact_meta.get("contact_geometry_feasible", False)),
            "fixed_object_offset_local_mm": OBJECT_OFFSET_MM.tolist(),
            "gripper_action": "EP37_PROFILE_ALIGNED_TO_EPISODE_ANCHOR",
            "ik_converged_frames": converged,
            "ik_total_frames": len(diag),
            "ik_joint_limit_violations": ik_limit_violations,
            "ik_joint_limit_clipped_frames": clipped_frames,
            "ik_p95_position_error_mm": p95_pos,
            "ik_p95_orientation_error_deg": p95_rot,
            "ik_orientation_weight_m_per_rad": ORIENTATION_WEIGHT,
            "solver_mode": solver_mode,
            "approach_blend_frames": int(anchor_frame),
            "approach_blend_start_frame": 0,
            "initial_pose_preserved": True,
            "episode_grasp_joint_target_rad": q_contact.tolist(),
            "reference_episode_act_passthrough": bool(ep == REFERENCE_EPISODE),
            "planned_latch_frame": planned_latch_frame,
            "source_close_frame": source_close_frame,
            "target_close_frame": int(target_close_frame),
            "gripper_blend_start_frame": int(gripper_blend_start_frame),
            "post_latch_lift_mode": (
                "ACT_PASSTHROUGH_REFERENCE" if ep == REFERENCE_EPISODE
                else "LATCH_ANCHORED_VERTICAL_CARTESIAN"
            ),
            "cartesian_lift_mm": CARTESIAN_LIFT_MM,
            "cartesian_lift_frames": CARTESIAN_LIFT_FRAMES,
            "post_latch_hold_frames": POST_LATCH_HOLD_FRAMES,
        }
        # B390.6.19.2: attach preflight diagnostics only after `meta` exists.
        meta["approach_collision_preflight"] = path_preflight
        meta["approach_repair"] = locals().get("approach_repair_meta", {"attempted": False})

        print(
            f"\nEP{ep:02d}: CONTACT_OPT "
            f"FIXED={contact_meta['fixed_pad_gap_mm']:.3f}mm "
            f"MOVING={contact_meta['moving_pad_gap_mm']:.3f}mm "
            f"SCORE={contact_meta['bilateral_gap_score_mm']:.3f}mm "
            f"DELTA_DEG={np.round(contact_meta.get('joint_delta_deg', []), 2).tolist()}"
        )
        print(
            f"EP{ep:02d}: ANCHOR={anchor_frame} SETTLE={settle_frame} "
            f"CLOSE={target_close_frame} PLANNED_LATCH={planned_latch_frame} "
            f"IK={converged}/{len(diag)} LIMIT={ik_limit_violations}"
        )

        ep_dir = REGISTERED_DIR / f"EP{ep:02d}"
        rep = run_episode(
            episode_id=ep,
            object_offset_mm=OBJECT_OFFSET_MM,
            registered_joint_targets=q_targets,
            registered_gripper_targets=gripper_targets,
            cartesian_lift_mm=CARTESIAN_LIFT_MM,
            cartesian_lift_frames=CARTESIAN_LIFT_FRAMES,
            post_latch_hold_frames=POST_LATCH_HOLD_FRAMES,
            reference_q0=ref_q0,
            registration_meta=meta,
            output_dir=ep_dir,
            table_cache=table,
        )
        rep["trajectory_registration"] = meta
        rep["cartesian_ik_diagnostics"] = {"summary": meta, "frames": diag}
        preclose_diag = preclose_contact_diagnostics(
            rep.get("records", []), int(target_close_frame)
        )
        rep["preclose_contact_diagnostics"] = preclose_diag
        rep_path = ep_dir / f"EP{ep:02d}.json"
        ep_dir.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        both = int(rep.get("pad_contact_frames", {}).get("both", 0))
        lift = float(rep.get("object_lift_mm", 0.0))
        latched = bool(rep.get("gripper_latched", False))
        finite = bool(rep.get("finite", False))
        frames = int(rep.get("frames_executed", 0))
        nonpad = int(rep.get("nonpad_jaw_contact_frames", 0))
        max_slip = float(rep.get("max_relative_slip_mm", 0.0))
        success = dynamic_grasp_success(
            finite=finite,
            frames=frames,
            latched=latched,
            both_pad_frames=both,
            lift_mm=lift,
            nonpad_frames=nonpad,
            ik_limit_violations=ik_limit_violations,
            max_slip_mm=max_slip,
            contact_geometry_feasible=bool(
                contact_meta.get("contact_geometry_feasible", False)
            ),
            preclose_object_displacement_mm=(
                0.0 if ep == REFERENCE_EPISODE
                else preclose_diag["preclose_max_object_displacement_mm"]
            ),
        )
        registered[str(ep)] = {
            "success": success,
            "latched": latched,
            "frames": frames,
            "both_pad_contact_frames": both,
            "object_lift_mm": lift,
            "max_relative_slip_mm": max_slip,
            "max_normal_force_N": float(rep.get("max_normal_force_N", 0.0)),
            "nonpad_jaw_contact_frames": nonpad,
            "finite": finite,
            "ik_converged_frames": converged,
            "ik_approach_frames": len(diag),
            "ik_joint_limit_violations": ik_limit_violations,
            "ik_joint_limit_clipped_frames": clipped_frames,
            "ik_p95_position_error_mm": p95_pos,
            "ik_p95_orientation_error_deg": p95_rot,
            "contact_optimization": contact_meta,
            "contact_geometry_feasible": bool(contact_meta.get("contact_geometry_feasible", False)),
            **preclose_diag,
            "cartesian_lift_diagnostics": {
                key: meta.get(key)
                for key in (
                    "cartesian_lift_latch_position_m",
                    "cartesian_lift_latch_orientation",
                    "cartesian_lift_last_position_error_mm",
                    "cartesian_lift_last_orientation_error_deg",
                    "cartesian_lift_last_iterations",
                    "cartesian_lift_command_mm",
                )
            },
            "gripper_time_shift_frames": gripper_shift_frames,
            "gripper_source_close_frame": source_close_frame,
            "gripper_target_close_frame": target_close_frame,
            "max_acceptable_relative_slip_mm": MAX_ACCEPTABLE_RELATIVE_SLIP_MM,
        }
        ik_summary[str(ep)] = meta

        if ep == REFERENCE_EPISODE:
            ik_label = "NOT_APPLIED (ACT PASSTHROUGH)"
            err_label = "P95_POS=N/A P95_ROT=N/A"
        else:
            ik_label = f"{converged}/{len(diag)}"
            err_label = f"P95_POS={p95_pos:.2f}mm P95_ROT={p95_rot:.2f}deg"
        print(
            f"EP{ep:02d}: IK={ik_label} IK_LIMIT={ik_limit_violations} "
            f"{err_label} SUCCESS={success} BOTH={both} "
            f"LIFT={lift:.2f}mm SLIP={max_slip:.2f}mm "
            f"PRECLOSE_UNILATERAL={preclose_diag['preclose_unilateral_contact_frames']} "
            f"PRECLOSE_OBJECT_SHIFT={preclose_diag['preclose_max_object_displacement_mm']:.2f}mm"
        )

    bcount = sum(int(bool(baseline[str(ep)]["success"])) for ep in EPISODES)
    rcount = sum(int(bool(registered[str(ep)]["success"])) for ep in EPISODES)
    summary = {
        "stage": "B390.5.3.6.19.18_worst_per_frame_minimum_slack_trajectory_repair",
        "episodes": EPISODES,
        "reference_episode": REFERENCE_EPISODE,
        "scene_hash": scene_hash,
        "active_scale": 0.0,
        "fixed_object_offset_local_mm": OBJECT_OFFSET_MM.tolist(),
        "settle_steps_before_registration": 100,
        "settled_object_positions_m": {str(ep): settled_positions[ep].tolist() for ep in EPISODES},
        "settled_object_position_spread_mm": settled_spread_mm,
        "anchor_frame_deltas_vs_previous_registration": {
            str(ep): anchor_frame_deltas[ep] for ep in EPISODES
        },
        "selected_contact_anchor_frames": {str(k): int(v) for k, v in anchor_frames.items()},
        "registration_mode": (
            "multi_frame_opposing_bilateral_contact_geometry_optimization"
            "+continuous_cartesian_approach"
            "+latch_anchored_vertical_cartesian_lift"
        ),
        "baseline": baseline,
        "registered": registered,
        "ik": ik_summary,
        "baseline_success_count": bcount,
        "registered_success_count": rcount,
        "success_count_delta": rcount - bcount,
        "same_object_offset_all_episodes": True,
        "cartesian_lift_mm": CARTESIAN_LIFT_MM,
        "cartesian_lift_frames": CARTESIAN_LIFT_FRAMES,
        "post_latch_hold_frames": POST_LATCH_HOLD_FRAMES,
        "contact_optimizer_max_joint_delta_rad": CONTACT_OPTIMIZER_MAX_DELTA_RAD,
        "contact_optimizer_wrist_roll_max_delta_rad": CONTACT_WRIST_ROLL_MAX_DELTA_RAD,
        "contact_regularization_mm_per_rad": CONTACT_REGULARIZATION_MM_PER_RAD,
        "contact_candidate_top_k": CONTACT_CANDIDATE_TOP_K,
        "contact_candidate_frame_range": [CONTACT_CANDIDATE_MIN_FRAME, CONTACT_CANDIDATE_MAX_FRAME],
        "approach_correction_window_frames": APPROACH_CORRECTION_WINDOW_FRAMES,
        "preclose_max_object_displacement_mm": PRE_CLOSE_MAX_OBJECT_DISPLACEMENT_MM,
        "collision_aware_contact_selection": True,
        "preclose_path_collision_preflight": True,
        "collision_bin_prefix": COLLISION_BIN_PREFIX,
        "substep_contact_trace_enabled": True,
        "registered_control_target_ramp": True,
        "contact_geometry_constraints": {
            "object_between_pads": True,
            "lateral_centering": True,
            "jaw_axis_alignment": "nearest_object_horizontal_principal_axis",
            "gap_accept_mm": CONTACT_GAP_ACCEPT_MM,
            "penetration_allow_mm": CONTACT_PENETRATION_ALLOW_MM,
            "lateral_accept_mm": CONTACT_LATERAL_ACCEPT_MM,
            "side_accept_mm": CONTACT_SIDE_ACCEPT_MM,
            "axis_alignment_min": CONTACT_AXIS_ALIGNMENT_MIN,
        },
        "gripper_close_gap_threshold_mm": GRIPPER_CLOSE_GAP_MM,
        "max_acceptable_relative_slip_mm": MAX_ACCEPTABLE_RELATIVE_SLIP_MM,
        "fixed_settle_hold_frames": SETTLE_HOLD_FRAMES,
        "reference_latch_frame_index": int(reference_latch_frame),
        "reference_latch_step": int(reference_latch_step),
        "reference_latch_target_rad": float(reference_latch_target),
        "post_latch_lift_policy": (
            "capture_each_episode_gripper_pose_at_latch_then_vertical_cartesian_lift"
        ),
        "original_source_modified": False,
        "original_xml_modified": False,
        "act_data_modified": False,
        "real_robot_connection": False,
        "torque_enable": False,
        "ppo_training": False,
        "elapsed_seconds": time.time() - started,
    }
    summary_path = OUT / "B390_5_3_6_19_20_joint_limit_aware_trajectory_repair_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    csv_path = OUT / "B390_5_3_6_19_20_joint_limit_aware_trajectory_repair_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "episode", "baseline_success", "registered_success", "latched",
            "both_pad_frames", "lift_mm", "slip_mm", "nonpad_frames",
            "ik_converged_frames", "ik_limit_violations",
            "contact_fixed_gap_mm", "contact_moving_gap_mm",
        ])
        for ep in EPISODES:
            b, r = baseline[str(ep)], registered[str(ep)]
            opt = r["contact_optimization"]
            w.writerow([
                ep, b["success"], r["success"], r["latched"],
                r["both_pad_contact_frames"], r["object_lift_mm"],
                r["max_relative_slip_mm"], r["nonpad_jaw_contact_frames"],
                r["ik_converged_frames"], r["ik_joint_limit_violations"],
                opt["fixed_pad_gap_mm"], opt["moving_pad_gap_mm"],
            ])

    print("\n========== B390.5.3.6.19 FINAL ==========")
    print(f"BASELINE_SUCCESS: {bcount}/5")
    print(f"CONTACT_GEOMETRY_CARTESIAN_LIFT_SUCCESS: {rcount}/5")
    print(f"SUCCESS_DELTA: {rcount - bcount}")
    for ep in EPISODES:
        b, r = baseline[str(ep)], registered[str(ep)]
        print(
            f"EP{ep:02d}: BASE={int(bool(b['success']))} "
            f"-> REGISTERED={int(bool(r['success']))} "
            f"LATCH={r['latched']} BOTH={r['both_pad_contact_frames']} "
            f"LIFT={r['object_lift_mm']:.2f}mm "
            f"SLIP={r['max_relative_slip_mm']:.2f}mm "
            f"IK_LIMIT={r['ik_joint_limit_violations']}"
        )
    print("SUMMARY:", summary_path)
    print("COMPARISON_CSV:", csv_path)
    print("ORIGINAL_SOURCE_MODIFIED: NO")
    print("ORIGINAL_XML_MODIFIED: NO")
    print("ACT_DATA_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("PPO_TRAINING: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B390_5_3_6_19_20_COMPLETE")

if __name__ == "__main__":
    main()
