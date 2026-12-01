#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B390.5.3.6.13: per-episode bilateral contact optimization + latch-anchored Cartesian lift.

Offline MuJoCo replay only. ACTIVE_SCALE must be exactly 0.0.
Each non-reference episode gets its own feasible closed-gripper pad-contact
configuration. The approach is solved continuously in Cartesian space. After
latch, the gripper holds its captured orientation and executes a smooth vertical
Cartesian lift from its own measured contact pose; no EP37 joint lift is copied.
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
TEMPLATE = PROJECT / "outputs/b390_mujoco/b390_5_3_6_4_grasp_anchor_registration/B390_5_3_6_3_generated_replay_template.py"
SCENE = PROJECT / "outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall/scene_b388_1_gap50.xml"
DATA = Path.home() / ".cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75/data/chunk-000/file-000.parquet"
ADAPTER_DIR = PROJECT / "outputs/b379_mujoco"
PREVIOUS_OUT = PROJECT / "outputs/b390_mujoco/b390_5_3_6_4_grasp_anchor_registration"
PREVIOUS_REGISTERED_DIR = PREVIOUS_OUT / "registered_grasp_anchor"
PREVIOUS_SUMMARY = PREVIOUS_OUT / "B390_5_3_6_4_contact_anchor_summary.json"
OUT = PROJECT / "outputs/b390_mujoco/b390_5_3_6_13_settled_scene_contact_lift"
REGISTERED_DIR = OUT / "registered_per_episode_contact_lift"
OBJECT_OFFSET_MM = np.array([8.0, -2.0, 8.0], dtype=float)
GRIPPER_CLOSE_GAP_MM = 60.0
MAX_ACCEPTABLE_RELATIVE_SLIP_MM = 40.0
TRACKING_SETTLE_TOL_DEG = 2.0
TRACKING_SETTLE_WINDOW = 5
SETTLE_HOLD_FRAMES = 5
GRIPPER_BLEND_FRAMES = 30
CARTESIAN_LIFT_MM = 100.0
CARTESIAN_LIFT_FRAMES = 90
POST_LATCH_HOLD_FRAMES = 12
CONTACT_OPTIMIZER_MAX_DELTA_RAD = 0.65
CONTACT_REGULARIZATION_MM_PER_RAD = 2.0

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

    ns = {"__name__": "__b390_5_3_6_13_template__"}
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



def optimize_pad_contact(
    m, d, qids, jids, fixed_pad_gid, moving_pad_gid, object_gid,
    seed_q, closed_gripper_rad, max_delta_rad=CONTACT_OPTIMIZER_MAX_DELTA_RAD,
):
    """Find an episode-specific arm pose that makes both pads touch the object."""
    from scipy.optimize import least_squares

    seed_q = np.asarray(seed_q, dtype=float).reshape(5)
    saved_qpos = d.qpos.copy()
    saved_qvel = d.qvel.copy()
    fromto = np.zeros(6, dtype=float)

    lo = np.full(5, -np.inf, dtype=float)
    hi = np.full(5, np.inf, dtype=float)
    for k, jid in enumerate(jids[:5]):
        if bool(m.jnt_limited[jid]):
            lo[k] = float(m.jnt_range[jid, 0]) + 0.01
            hi[k] = float(m.jnt_range[jid, 1]) - 0.01
    lo = np.maximum(lo, seed_q - float(max_delta_rad))
    hi = np.minimum(hi, seed_q + float(max_delta_rad))
    require(np.all(lo < hi), "CONTACT_OPTIMIZER_EMPTY_JOINT_BOUNDS")

    def gaps(q):
        d.qpos[qids[:5]] = np.asarray(q, dtype=float)
        d.qpos[qids[5]] = float(closed_gripper_rad)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        fixed = float(mujoco.mj_geomDistance(
            m, d, int(fixed_pad_gid), int(object_gid), 1.0, fromto
        )) * 1000.0
        moving = float(mujoco.mj_geomDistance(
            m, d, int(moving_pad_gid), int(object_gid), 1.0, fromto
        )) * 1000.0
        return np.asarray([fixed, moving], dtype=float)

    best = None
    try:
        # Multi-start around the episode's own best bilateral frame. The
        # regularizer keeps the solution near that episode's demonstrated pose.
        starts = [
            seed_q,
            np.clip(seed_q + np.array([0.08, 0.0, -0.08, 0.0, 0.0]), lo, hi),
            np.clip(seed_q + np.array([-0.08, 0.0, 0.08, 0.0, 0.0]), lo, hi),
            np.clip(seed_q + np.array([0.0, 0.08, -0.04, -0.04, 0.0]), lo, hi),
            np.clip(seed_q + np.array([0.0, -0.08, 0.04, 0.04, 0.0]), lo, hi),
        ]

        for start_q in starts:
            def residual(q):
                g = gaps(q)
                reg = CONTACT_REGULARIZATION_MM_PER_RAD * (q - seed_q)
                return np.concatenate((g, reg))

            fit = least_squares(
                residual,
                np.clip(start_q, lo, hi),
                bounds=(lo, hi),
                method="trf",
                max_nfev=100,
                ftol=1e-7,
                xtol=1e-7,
                gtol=1e-7,
            )
            g = gaps(fit.x)
            score = float(np.abs(g).sum() + 1.0 * np.linalg.norm(fit.x - seed_q))
            if best is None or score < best["score"]:
                best = {
                    "q": fit.x.copy(),
                    "gaps": g.copy(),
                    "score": score,
                    "optimizer_success": bool(fit.success),
                    "nfev": int(fit.nfev),
                }
    finally:
        d.qpos[:] = saved_qpos
        d.qvel[:] = saved_qvel
        mujoco.mj_forward(m, d)

    require(best is not None, "CONTACT_OPTIMIZER_NO_CANDIDATE")
    return best["q"], {
        "fixed_pad_gap_mm": float(best["gaps"][0]),
        "moving_pad_gap_mm": float(best["gaps"][1]),
        "bilateral_gap_score_mm": float(np.abs(best["gaps"]).sum()),
        "joint_delta_deg": np.rad2deg(best["q"] - seed_q).tolist(),
        "optimizer_success": best["optimizer_success"],
        "optimizer_function_evaluations": best["nfev"],
        "closed_gripper_target_rad": float(closed_gripper_rad),
        "max_joint_delta_rad": float(max_delta_rad),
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

    print("========== B390.5.3.6.13 SETTLED-SCENE CONTACT + CARTESIAN LIFT ==========")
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
    (OUT / "B390_5_3_6_13_generated_replay_template.py").write_text(
        generated, encoding="utf-8"
    )

    print("\n========== EPISODE CONTACT ANCHORS ==========")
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
        anchor_frame = int(anchor_frames[ep])
        p_anchor, R_anchor = poses[ep][anchor_frame]
        source_anchor_q = action_q[ep][anchor_frame, :5].copy()

        if ep == REFERENCE_EPISODE:
            # Do not alter the known-good EP37 baseline.
            q_contact = source_anchor_q.copy()
            contact_meta = {
                "mode": "REFERENCE_ACT_PASSTHROUGH",
                "fixed_pad_gap_mm": gap_rows[ep][anchor_frame]["fixed_pad_gap_mm"],
                "moving_pad_gap_mm": gap_rows[ep][anchor_frame]["moving_pad_gap_mm"],
                "bilateral_gap_score_mm": gap_rows[ep][anchor_frame]["bilateral_gap_score_mm"],
            }
            q_targets = action_q[ep][:, :5].copy()
            diag = []
            solver_mode = "REFERENCE_ACT_PASSTHROUGH"
            approach_step_deg = np.asarray([], dtype=float)
        else:
            q_contact, contact_meta = optimize_pad_contact(
                m, d, qids, jids,
                fixed_pad_gid, moving_pad_gid, object_gid,
                source_anchor_q, reference_latch_target,
            )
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
                alpha = smoothstep5(k / float(max(1, anchor_frame)))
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

        raw_target_range_exceedances = 0
        for k, jid in enumerate(jids[:5]):
            if bool(m.jnt_limited[jid]):
                lo = float(m.jnt_range[jid, 0]) + LIMIT_MARGIN
                hi = float(m.jnt_range[jid, 1]) - LIMIT_MARGIN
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
            "mode": "per_episode_pad_contact_optimization_and_cartesian_lift",
            "reference_episode": REFERENCE_EPISODE,
            "episode": ep,
            "end_effector_body": "gripper",
            "episode_contact_anchor_frame": anchor_frame,
            "reference_contact_anchor_frame": ref_anchor,
            "source_episode_contact_gaps_mm": gap_rows[ep][anchor_frame],
            "per_episode_optimized_contact": contact_meta,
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
        success = (
            finite and frames == 359 and latched and both >= 30
            and lift >= 30.0 and nonpad == 0 and ik_limit_violations == 0
            and max_slip <= MAX_ACCEPTABLE_RELATIVE_SLIP_MM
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
            f"LIFT={lift:.2f}mm SLIP={max_slip:.2f}mm"
        )

    bcount = sum(int(bool(baseline[str(ep)]["success"])) for ep in EPISODES)
    rcount = sum(int(bool(registered[str(ep)]["success"])) for ep in EPISODES)
    summary = {
        "stage": "B390.5.3.6.13_anchor_refresh_settled_scene_contact_and_cartesian_lift",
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
        "registration_mode": (
            "per_episode_closed_pad_gap_optimization"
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
        "contact_regularization_mm_per_rad": CONTACT_REGULARIZATION_MM_PER_RAD,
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
    summary_path = OUT / "B390_5_3_6_13_settled_scene_contact_lift_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    csv_path = OUT / "B390_5_3_6_13_settled_scene_contact_lift_comparison.csv"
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

    print("\n========== B390.5.3.6.13 FINAL ==========")
    print(f"BASELINE_SUCCESS: {bcount}/5")
    print(f"PER_EPISODE_CONTACT_CARTESIAN_LIFT_SUCCESS: {rcount}/5")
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
    print("B390_5_3_6_13_COMPLETE")

if __name__ == "__main__":
    main()
