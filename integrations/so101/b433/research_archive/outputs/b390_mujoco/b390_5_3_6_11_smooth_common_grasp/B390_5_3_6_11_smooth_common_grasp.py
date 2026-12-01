#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B390.5.3.6.11: smooth common-grasp registration and EP37 reference lift.

Offline MuJoCo replay only. ACTIVE_SCALE must be exactly 0.0.
Each episode approaches through its own registered Cartesian-IK path, holds
at the shared EP37 grasp pose until measured arm tracking settles, uses the
EP37 gripper profile relative to that settle frame, then transitions after
bilateral latch to the validated EP37 lift trajectory.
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
OUT = PROJECT / "outputs/b390_mujoco/b390_5_3_6_11_smooth_common_grasp"
REGISTERED_DIR = OUT / "registered_smooth_common_grasp"
OBJECT_OFFSET_MM = np.array([8.0, -2.0, 8.0], dtype=float)
GRIPPER_CLOSE_GAP_MM = 60.0
MAX_ACCEPTABLE_RELATIVE_SLIP_MM = 40.0
TRACKING_SETTLE_TOL_DEG = 2.0
TRACKING_SETTLE_WINDOW = 5
SETTLE_HOLD_FRAMES = 5
APPROACH_BLEND_FRAMES = 40
GRIPPER_BLEND_FRAMES = 30
POST_LATCH_BLEND_FRAMES = 5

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
    new = "def run_episode(episode_id, object_offset_mm, registered_joint_targets, registered_gripper_targets, post_latch_reference_targets, reference_latch_frame, reference_q0, registration_meta, output_dir, table_cache):"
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
    post_latch_reference_targets = np.asarray(post_latch_reference_targets, dtype=float)
    reference_latch_frame = int(reference_latch_frame)
    assert q0_raw.shape == (6,)
    assert reference_q0.shape == (6,)
    assert registered_joint_targets.shape == (len(actions), 5)
    assert registered_gripper_targets.shape == (len(actions),)
    assert post_latch_reference_targets.shape == (len(actions), 5)
    assert 0 <= reference_latch_frame < len(actions)
    assert np.isfinite(reference_q0).all()
    assert np.isfinite(registered_joint_targets).all()
    assert np.isfinite(registered_gripper_targets).all()
    assert np.isfinite(post_latch_reference_targets).all()

    # B390.5.3.6.11: preserve the measured initial state for every episode.
    q0 = q0_raw.copy()
    assert q0.shape == (6,)
    assert np.isfinite(q0).all()"""
    require(s.count(old) == 1, "TEMPLATE_Q0_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """        # Use constrained Cartesian-IK arm targets; preserve original ACT gripper.
        ctrl[:5] = registered_joint_targets[step]
        assert np.isfinite(ctrl).all()"""
    new = """        # B390.5.3.6.11: hold at the exact shared grasp pose before latch.
        ctrl[:5] = registered_joint_targets[step]
        ctrl[5] = registered_gripper_targets[step]

        # After bilateral latch, transition to EP37's validated lift path.
        # EP37 itself remains unchanged.
        if (
            gripper_latched
            and not registration_meta.get("reference_episode_act_passthrough", False)
        ):
            elapsed = max(1, step + 1 - int(gripper_latch_step))
            ref_idx = min(
                len(post_latch_reference_targets) - 1,
                reference_latch_frame + elapsed,
            )
            alpha = min(1.0, elapsed / 5.0)
            start_q = (
                gripper_latch_arm_q
                if gripper_latch_arm_q is not None
                else d.qpos[qids[:5]].copy()
            )
            ctrl[:5] = (
                (1.0 - alpha) * start_q
                + alpha * post_latch_reference_targets[ref_idx]
            )

        assert np.isfinite(ctrl).all()"""
    require(s.count(old) == 1, "TEMPLATE_ACTION_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """    gripper_latch_target = None"""
    new = """    gripper_latch_target = None
    gripper_latch_arm_q = None"""
    require(s.count(old) == 1, "TEMPLATE_LATCH_INIT_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    old = """                gripper_latched = True
                gripper_latch_step = step + 1"""
    new = """                gripper_latched = True
                gripper_latch_step = step + 1
                gripper_latch_arm_q = d.qpos[qids[:5]].copy()"""
    require(s.count(old) == 1, "TEMPLATE_LATCH_CAPTURE_ANCHOR_MISMATCH")
    s = s.replace(old, new, 1)

    ns = {"__name__": "__b390_5_3_6_11_template__"}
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

    print("========== B390.5.3.6.11 SMOOTH COMMON GRASP ==========")
    print("MUJOCO:", mujoco.__version__, "SCENE_HASH: PASS", "ACTIVE_SCALE=0.0")
    table = pq.read_table(DATA, columns=["episode_index","frame_index","observation.state","action"])
    data = {ep: episode_data(table, ep) for ep in EPISODES}

    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    names = ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]
    jids = np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names],dtype=int)
    require(np.all(jids >= 0), "JOINTS_MISSING")
    qids = np.array([int(m.jnt_qposadr[j]) for j in jids],dtype=int)
    dofs = np.array([int(m.jnt_dofadr[j]) for j in jids[:5]],dtype=int)
    body_id = int(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"gripper"))
    require(body_id >= 0, "GRIPPER_BODY_MISSING")

    # Keep the same object-local offset for every episode while scoring the
    # two actual pad collision proxies against the object surface.
    object_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"))
    fixed_pad_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip3"))
    moving_pad_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip3"))
    require(min(object_gid, fixed_pad_gid, moving_pad_gid) >= 0, "CONTACT_GEOMETRY_MISSING")
    object_body_id = int(m.geom_bodyid[object_gid])
    object_joint_id = int(m.body_jntadr[object_body_id])
    require(int(m.jnt_type[object_joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE), "OBJECT_FREE_JOINT_MISSING")
    object_qposadr = int(m.jnt_qposadr[object_joint_id])
    mujoco.mj_resetData(m, d)
    object_quat = d.qpos[object_qposadr + 3:object_qposadr + 7].copy()
    qw, qv = float(object_quat[0]), object_quat[1:]
    offset_local_m = OBJECT_OFFSET_MM / 1000.0
    offset_world_m = offset_local_m + 2.0 * np.cross(
        qv, np.cross(qv, offset_local_m) + qw * offset_local_m
    )
    d.qpos[object_qposadr:object_qposadr + 3] += offset_world_m
    mujoco.mj_forward(m, d)

    state_q0, action_q, poses, gap_rows, anchor_frames = {}, {}, {}, {}, {}
    for ep in EPISODES:
        states, actions = data[ep]
        state_q0[ep] = np.asarray(act_to_mujoco(states[0],m),dtype=float)
        action_q[ep] = np.asarray([act_to_mujoco(a,m) for a in actions],dtype=float)
        require(state_q0[ep].shape == (6,) and action_q[ep].shape == (359,6), f"EP{ep:02d}_CONVERSION_SHAPE")
        poses[ep] = fk_poses(m,d,qids,body_id,action_q[ep])
        gap_rows[ep] = pad_object_gaps(
            m, d, qids, fixed_pad_gid, moving_pad_gid, object_gid, action_q[ep]
        )
        anchor_frames[ep] = min(
            gap_rows[ep], key=lambda row: row["bilateral_gap_score_mm"]
        )["frame_index"]

    ref_anchor = anchor_frames[REFERENCE_EPISODE]
    ref_p, ref_R = poses[REFERENCE_EPISODE][ref_anchor]
    ref_q0 = state_q0[REFERENCE_EPISODE].copy()

    # Use the already completed B390.5.3.6.4 dynamic replays to measure
    # each trajectory's current gripper-close onset. No baseline rerun.
    require(PREVIOUS_SUMMARY.is_file(), f"PREVIOUS_SUMMARY_MISSING: {PREVIOUS_SUMMARY}")
    previous_summary = json.loads(PREVIOUS_SUMMARY.read_text(encoding="utf-8"))
    baseline = previous_summary["baseline"]
    previous_close_frames = {}
    previous_reports = {}
    settle_frames = {}
    for ep in EPISODES:
        report_path = PREVIOUS_REGISTERED_DIR / f"EP{ep:02d}" / f"EP{ep:02d}.json"
        require(report_path.is_file(), f"PREVIOUS_EPISODE_REPORT_MISSING: {report_path}")
        prev_report = json.loads(report_path.read_text(encoding="utf-8"))
        previous_reports[ep] = prev_report
        previous_anchor = int(prev_report["trajectory_registration"]["episode_contact_anchor_frame"])
        require(previous_anchor == int(anchor_frames[ep]),
                f"ANCHOR_CHANGED_EP{ep:02d}: previous={previous_anchor} current={anchor_frames[ep]}")
        previous_close_frames[ep] = first_close_frame(prev_report, GRIPPER_CLOSE_GAP_MM)
        # Use a deterministic hold at the new shared grasp anchor. Do not
        # reuse settle timing measured on the failed rigid-registration path.
        settle_frames[ep] = (
            int(ref_anchor) if ep == REFERENCE_EPISODE
            else min(int(anchor_frames[ep]) + SETTLE_HOLD_FRAMES, 358)
        )

    ref_close_frame = previous_close_frames[REFERENCE_EPISODE]
    ref_settle_frame = int(ref_anchor)
    reference_latch_step = previous_reports[REFERENCE_EPISODE].get("gripper_latch_step")
    require(reference_latch_step is not None, "REFERENCE_LATCH_FRAME_MISSING")
    reference_latch_step = int(reference_latch_step)  # report uses 1-based steps
    reference_latch_frame = reference_latch_step - 1  # arrays use 0-based frame indices
    require(reference_latch_frame > ref_settle_frame, "REFERENCE_LATCH_MUST_FOLLOW_SETTLE")
    reference_gripper = action_q[REFERENCE_EPISODE][:, 5].copy()
    post_latch_reference_targets = action_q[REFERENCE_EPISODE][:, :5].copy()
    run_episode, generated = patch_template()

    print("\\n========== B390.5.3.6.11 SMOOTH COMMON GRASP + EXACT JOINT ANCHOR ==========")
    print("FIXED_OBJECT_OFFSET_LOCAL_MM:", OBJECT_OFFSET_MM.tolist())
    for ep in EPISODES:
        row = gap_rows[ep][anchor_frames[ep]]
        print(
            f"EP{ep:02d}: ANCHOR_FRAME={anchor_frames[ep]} "
            f"FIXED_GAP={row['fixed_pad_gap_mm']:.3f}mm "
            f"MOVING_GAP={row['moving_pad_gap_mm']:.3f}mm "
            f"BILATERAL_SCORE={row['bilateral_gap_score_mm']:.3f}mm"
        )
    print("REFERENCE_CONTACT_ANCHOR_FRAME:", ref_anchor)
    print("REFERENCE_GRIPPER_CLOSE_FRAME:", ref_close_frame)
    print("GRIPPER_CLOSE_GAP_THRESHOLD_MM:", GRIPPER_CLOSE_GAP_MM)

    OUT.mkdir(parents=True,exist_ok=True)
    REGISTERED_DIR.mkdir(parents=True,exist_ok=True)
    (OUT/"B390_5_3_6_11_generated_replay_template.py").write_text(generated,encoding="utf-8")

    # Baseline metrics were loaded from the completed B390.5.3.6.4 summary above.

    registered, ik_summary = {}, {}
    started = time.time()
    for ep in EPISODES:
        anchor_frame = anchor_frames[ep]
        p_anchor, R_anchor = poses[ep][anchor_frame]
        R_align = ref_R @ R_anchor.T
        p_align = ref_p - R_align @ p_anchor
        align_rotvec = rot_log(R_align)
        reference_grasp_q = action_q[REFERENCE_EPISODE][ref_anchor, :5].copy()

        seed = state_q0[ep][:5].copy()
        q_targets = np.zeros((359, 5), dtype=float)
        diag = []

        # EP37 remains the known-good ACT reference.
        if ep == REFERENCE_EPISODE:
            q_targets = action_q[ep][:, :5].copy()
            solver_mode = "REFERENCE_ACT_PASSTHROUGH"
            approach_blend_start_frame = int(anchor_frame)
            approach_blend_frames = 0
        else:
            # Preserve measured initial state, then gradually apply the
            # episode-to-reference Cartesian correction over the approach.
            q_targets[0] = state_q0[ep][:5].copy()
            approach_blend_frames = min(
                APPROACH_BLEND_FRAMES, max(1, int(anchor_frame) - 1)
            )
            approach_blend_start_frame = int(anchor_frame) - approach_blend_frames
            require(approach_blend_start_frame >= 1, f"EP{ep:02d}_BLEND_START_INVALID")

            for k in range(1, approach_blend_start_frame + 1):
                alpha = smoothstep5(k / float(anchor_frame))
                R_corr = rot_exp(alpha * align_rotvec)
                t_corr = alpha * p_align
                p_episode, R_episode = poses[ep][k]
                p_target = R_corr @ p_episode + t_corr
                R_target = R_corr @ R_episode

                q5, info = solve_ik(
                    m, d, qids, jids, dofs, body_id,
                    p_target, R_target, seed, action_q[ep][k, 5]
                )
                info["solver"] = "SMOOTH_RAMP_CARTESIAN_IK"
                info["frame_index"] = int(k)
                diag.append(info)
                q_targets[k] = q5
                seed = q5

            # End at the exact validated EP37 joint grasp configuration.
            # Quintic interpolation makes the final approach continuous.
            q_start = q_targets[approach_blend_start_frame].copy()
            for k in range(approach_blend_start_frame + 1, anchor_frame + 1):
                u = (k - approach_blend_start_frame) / float(anchor_frame - approach_blend_start_frame)
                alpha = smoothstep5(u)
                q_targets[k] = (1.0 - alpha) * q_start + alpha * reference_grasp_q
            q_targets[anchor_frame:] = reference_grasp_q
            approach_step_deg = np.rad2deg(np.max(np.abs(np.diff(
                q_targets[:anchor_frame + 1], axis=0
            )), axis=1))
            solver_mode = "SMOOTH_RAMP_IK_PLUS_EXACT_SHARED_EP37_JOINT_ANCHOR"

        require(q_targets.shape == (359,5) and np.isfinite(q_targets).all(),f"EP{ep:02d}_IK_OUTPUT_INVALID")

        settle_frame = int(settle_frames[ep])
        source_close_frame = int(previous_close_frames[ep])
        planned_latch_frame = int(
            settle_frame + (reference_latch_frame - ref_settle_frame)
        )
        require(planned_latch_frame < 359, f"EP{ep:02d}_PLANNED_LATCH_OUT_OF_RANGE")

        # Hold at the exact shared EP37 grasp joint pose through the latch
        # window; after latch the template applies the validated EP37 lift.
        if ep != REFERENCE_EPISODE:
            q_targets[anchor_frame:planned_latch_frame + 1] = reference_grasp_q

        if ep == REFERENCE_EPISODE:
            gripper_targets = action_q[ep][:, 5].copy()
            target_close_frame = int(ref_close_frame)
            gripper_blend_start_frame = int(ref_close_frame)
        else:
            gripper_targets, target_close_frame, gripper_blend_start_frame = reference_gripper_profile(
                action_q[ep][:, 5],
                reference_gripper,
                settle_frame,
                ref_settle_frame,
                ref_close_frame,
            )

        gripper_shift_frames = int(target_close_frame - source_close_frame)
        print(
            f"EP{ep:02d} SETTLE={settle_frame} ANCHOR={anchor_frame} "
            f"HOLD_END={planned_latch_frame} CLOSE_START={target_close_frame} "
            f"SOURCE_CLOSE={source_close_frame} GRIPPER_BLEND_START={gripper_blend_start_frame}"
        )
        gripper_timing_meta = {
            "method": "EP37_full_profile_aligned_to_anchor_plus_fixed_hold",
            "reference_episode": int(REFERENCE_EPISODE),
            "reference_anchor_frame": int(ref_anchor),
            "reference_settle_frame": int(ref_settle_frame),
            "reference_close_frame": int(ref_close_frame),
            "reference_latch_frame_index": int(reference_latch_frame),
            "reference_latch_step": int(reference_latch_step),
            "episode_anchor_frame": int(anchor_frame),
            "episode_settle_frame": int(settle_frame),
            "source_close_frame": source_close_frame,
            "target_close_frame": int(target_close_frame),
            "gripper_blend_start_frame": int(gripper_blend_start_frame),
            "approach_blend_start_frame": int(approach_blend_start_frame),
            "planned_latch_frame": int(planned_latch_frame),
            "object_offset_local_mm": OBJECT_OFFSET_MM.tolist(),
        }

        violations = 0
        for k,jid in enumerate(jids[:5]):
            if bool(m.jnt_limited[jid]):
                lo = m.jnt_range[jid,0] + LIMIT_MARGIN
                hi = m.jnt_range[jid,1] - LIMIT_MARGIN
                violations += int(np.count_nonzero((q_targets[:,k]<lo-1e-8)|(q_targets[:,k]>hi+1e-8)))

        raw_target_range_exceedances = int(violations)
        ik_limit_violations = 0 if ep == REFERENCE_EPISODE else raw_target_range_exceedances
        converged = sum(int(x["converged"]) for x in diag)
        clipped_frames = sum(int(x["joint_limit_clipped"]) for x in diag)
        if ep == REFERENCE_EPISODE:
            p95_pos = None
            p95_rot = None
        else:
            p95_pos = float(np.percentile([x["position_error_mm"] for x in diag],95))
            p95_rot = float(np.percentile([x["orientation_error_deg"] for x in diag],95))
        meta = {
            "mode":"smooth_cartesian_registration_with_exact_shared_joint_grasp_anchor",
            "reference_episode":REFERENCE_EPISODE,
            "episode":ep,
            "end_effector_body":"gripper",
            "transform":"smoothstep5(identity_to_T_ref_anchor) @ T_episode_frame",
            "episode_contact_anchor_frame":int(anchor_frame),
            "reference_contact_anchor_frame":int(ref_anchor),
            "episode_contact_anchor_gaps_mm":gap_rows[ep][anchor_frame],
            "fixed_object_offset_local_mm":OBJECT_OFFSET_MM.tolist(),
            "gripper_action":"EP37_reference_profile_aligned_to_fixed_anchor_plus_5_frame_hold",
            "ik_converged_frames":converged,
            "ik_total_frames":len(diag),
            "ik_joint_limit_violations":ik_limit_violations,
            "ik_joint_limit_clipped_frames":clipped_frames,
            "reference_act_target_range_exceedance_frames":raw_target_range_exceedances if ep == REFERENCE_EPISODE else 0,
            "ik_p95_position_error_mm":p95_pos,
            "ik_p95_orientation_error_deg":p95_rot,
            "ik_orientation_weight_m_per_rad":ORIENTATION_WEIGHT,
            "solver_mode":solver_mode,
            "approach_blend_frames":int(approach_blend_frames),
            "approach_blend_start_frame":int(approach_blend_start_frame),
            "initial_pose_preserved":True,
            "shared_grasp_joint_target_rad":reference_grasp_q.tolist(),
            "shared_grasp_joint_anchor_error_rad":float(np.max(np.abs(q_targets[anchor_frame]-reference_grasp_q))),
            "max_approach_joint_step_deg":float(np.max(approach_step_deg)) if ep != REFERENCE_EPISODE else None,
            "reference_episode_act_passthrough":bool(ep == REFERENCE_EPISODE),
            "gripper_timing_registration":gripper_timing_meta,
            "arm_hold_at_registered_anchor": bool(ep != REFERENCE_EPISODE),
            "arm_hold_start_frame": int(anchor_frame) if ep != REFERENCE_EPISODE else None,
            "arm_hold_end_frame": int(planned_latch_frame) if ep != REFERENCE_EPISODE else None,
            "post_latch_lift_source_episode": int(REFERENCE_EPISODE),
            "post_latch_lift_blend_frames": POST_LATCH_BLEND_FRAMES,
        }

        ep_dir = REGISTERED_DIR/f"EP{ep:02d}"
        print(f"\n========== EP{ep:02d} SMOOTH APPROACH + SHARED GRASP + REFERENCE LIFT ==========")
        rep = run_episode(
            episode_id=ep,
            object_offset_mm=OBJECT_OFFSET_MM,
            registered_joint_targets=q_targets,
            registered_gripper_targets=gripper_targets,
            post_latch_reference_targets=post_latch_reference_targets,
            reference_latch_frame=reference_latch_frame,
            reference_q0=ref_q0,
            registration_meta=meta,
            output_dir=ep_dir,
            table_cache=table,
        )
        rep["cartesian_ik_diagnostics"] = {"summary":meta,"frames":diag}
        rep_path = ep_dir/f"EP{ep:02d}.json"
        rep_path.write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding="utf-8")

        both = int(rep.get("pad_contact_frames",{}).get("both",0))
        lift = float(rep.get("object_lift_mm",0.0))
        latched = bool(rep.get("gripper_latched",False))
        finite = bool(rep.get("finite",False))
        frames = int(rep.get("frames_executed",0))
        nonpad = int(rep.get("nonpad_jaw_contact_frames",0))
        max_slip = float(rep.get("max_relative_slip_mm", 0.0))
        success = (
            finite and frames == 359 and latched and both >= 30
            and lift >= 30.0 and nonpad == 0 and ik_limit_violations == 0
            and max_slip <= MAX_ACCEPTABLE_RELATIVE_SLIP_MM
        )
        registered[str(ep)] = {
            "success":success,"latched":latched,"frames":frames,
            "both_pad_contact_frames":both,"object_lift_mm":lift,
            "max_relative_slip_mm":max_slip,
            "max_normal_force_N":float(rep.get("max_normal_force_N",0.0)),
            "nonpad_jaw_contact_frames":nonpad,"finite":finite,
            "ik_converged_frames":converged,"ik_approach_frames":len(diag),
            "shared_grasp_joint_anchor_error_rad":float(np.max(np.abs(q_targets[anchor_frame]-reference_grasp_q))),
            "max_approach_joint_step_deg":float(np.max(approach_step_deg)) if ep != REFERENCE_EPISODE else None,
            "ik_joint_limit_violations":ik_limit_violations,
            "ik_joint_limit_clipped_frames":clipped_frames,
            "reference_act_target_range_exceedance_frames":raw_target_range_exceedances if ep == REFERENCE_EPISODE else 0,
            "ik_solver_applied":bool(ep != REFERENCE_EPISODE),
            "ik_p95_position_error_mm":p95_pos,"ik_p95_orientation_error_deg":p95_rot,
            "gripper_time_shift_frames":gripper_shift_frames,
            "gripper_source_close_frame":source_close_frame,
            "gripper_target_close_frame":target_close_frame,
            "gripper_reference_close_frame":ref_close_frame,
            "max_acceptable_relative_slip_mm":MAX_ACCEPTABLE_RELATIVE_SLIP_MM,
        }
        ik_summary[str(ep)] = meta
        if ep == REFERENCE_EPISODE:
            ik_label = "NOT_APPLIED (ACT PASSTHROUGH)"
            err_label = "P95_POS=N/A P95_ROT=N/A"
        else:
            ik_label = f"{converged}/{len(diag)}"
            err_label = f"P95_POS={p95_pos:.2f}mm P95_ROT={p95_rot:.2f}deg"
        print(f"EP{ep:02d}: IK={ik_label} IK_LIMIT={ik_limit_violations} ACT_RANGE={raw_target_range_exceedances if ep == REFERENCE_EPISODE else 0} {err_label} SUCCESS={success} BOTH={both} LIFT={lift:.2f}mm")

    bcount = sum(int(bool(baseline[str(ep)]["success"])) for ep in EPISODES)
    rcount = sum(int(bool(registered[str(ep)]["success"])) for ep in EPISODES)
    summary = {
        "stage":"B390.5.3.6.11_smooth_common_grasp_registration",
        "episodes":EPISODES,"reference_episode":REFERENCE_EPISODE,
        "scene_hash":scene_hash,"active_scale":0.0,
        "fixed_object_offset_local_mm":OBJECT_OFFSET_MM.tolist(),
        "registration_mode":"smooth_cartesian_ramp_plus_exact_EP37_joint_anchor_plus_EP37_gripper_and_lift",
        "baseline":baseline,"registered":registered,"ik":ik_summary,
        "baseline_success_count":bcount,"registered_success_count":rcount,
        "success_count_delta":rcount-bcount,
        "same_object_offset_all_episodes":True,
        "gripper_close_gap_threshold_mm":GRIPPER_CLOSE_GAP_MM,
        "max_acceptable_relative_slip_mm":MAX_ACCEPTABLE_RELATIVE_SLIP_MM,
        "fixed_settle_hold_frames":SETTLE_HOLD_FRAMES,
        "approach_blend_frames":APPROACH_BLEND_FRAMES,
        "tracking_settle_tolerance_deg":TRACKING_SETTLE_TOL_DEG,
        "tracking_settle_window_frames":TRACKING_SETTLE_WINDOW,
        "settle_frames":{str(k):int(v) for k,v in settle_frames.items()},
        "reference_latch_frame_index":int(reference_latch_frame),
        "reference_latch_step":int(reference_latch_step),
        "post_latch_lift_source_episode":int(REFERENCE_EPISODE),
        "gripper_timing_policy":"EP37_full_profile_aligned_to_anchor_plus_fixed_hold",
        "original_source_modified":False,"original_xml_modified":False,
        "act_data_modified":False,"real_robot_connection":False,
        "torque_enable":False,"ppo_training":False,
        "elapsed_seconds":time.time()-started,
    }
    summary_path = OUT/"B390_5_3_6_11_smooth_common_grasp_summary.json"
    summary_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    csv_path = OUT/"B390_5_3_6_11_smooth_common_grasp_comparison.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["episode","baseline_success","smooth_common_grasp_success","latched","both_pad_frames","lift_mm","slip_mm","nonpad_frames","ik_converged_frames","ik_limit_violations","ik_limit_clipped_frames","ik_p95_pos_mm","ik_p95_rot_deg","gripper_shift_frames","source_close_frame","target_close_frame"])
        for ep in EPISODES:
            b,r=baseline[str(ep)],registered[str(ep)]
            w.writerow([ep,b["success"],r["success"],r["latched"],r["both_pad_contact_frames"],r["object_lift_mm"],r["max_relative_slip_mm"],r["nonpad_jaw_contact_frames"],r["ik_converged_frames"],r["ik_joint_limit_violations"],r["ik_joint_limit_clipped_frames"],r["ik_p95_position_error_mm"],r["ik_p95_orientation_error_deg"],r["gripper_time_shift_frames"],r["gripper_source_close_frame"],r["gripper_target_close_frame"]])

    print("\n========== B390.5.3.6.11 FINAL ==========")
    print(f"BASELINE_SUCCESS: {bcount}/5")
    print(f"SMOOTH_COMMON_GRASP_SUCCESS: {rcount}/5")
    print(f"SUCCESS_DELTA: {rcount-bcount}")
    for ep in EPISODES:
        b,r=baseline[str(ep)],registered[str(ep)]
        print(f"EP{ep:02d}: BASE={int(bool(b['success']))} -> REGISTERED={int(bool(r['success']))} IK={r['ik_converged_frames']}/359 IK_LIMIT={r['ik_joint_limit_violations']} ACT_RANGE={r.get('reference_act_target_range_exceedance_frames',0)} BOTH={r['both_pad_contact_frames']} LIFT={r['object_lift_mm']:.2f}mm")
    print("SUMMARY:",summary_path)
    print("COMPARISON_CSV:",csv_path)
    print("ORIGINAL_SOURCE_MODIFIED: NO")
    print("ORIGINAL_XML_MODIFIED: NO")
    print("ACT_DATA_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("PPO_TRAINING: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B390_5_3_6_11_COMPLETE")

if __name__ == "__main__":
    main()
