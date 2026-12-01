#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B390.5.3.6.2 — Five-trajectory joint-space registration with a fixed object pose.

Registration:
  * EP37 is the reference robot starting pose (the only successful trajectory
    at the best shared object coordinate in B390.5.3.6.1).
  * Each episode's first five arm joints are shifted by one constant offset so
    all five trajectories start at the EP37 arm pose.
  * The gripper joint is not shifted.
  * The object-local offset is identical for every episode: [8, -2, 8] mm.

This is joint-space trajectory registration, not Cartesian end-effector IK.
Offline MuJoCo replay only. ACTIVE_SCALE must remain exactly 0.0.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

EPISODES = [0, 18, 37, 56, 74]
REFERENCE_EPISODE = 37
EXPECTED_SCENE_HASH = "a8738da72e04bf081a012c36fe9ac97fc238201237c959529f85f01304c562cf"

SOURCE = Path("outputs/b390_mujoco/b390_3_pad_radius_3mm/B390_3_3mm.py")
DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)
SCENE = (
    Path("outputs/b386_mujoco/b386_9_84")
    / "scene_v15_shifted_wall"
    / "scene_b388_1_gap50.xml"
)

OUT = Path("outputs/b390_mujoco/b390_5_3_6_2_trajectory_registration")
BASELINE_DIR = OUT / "baseline_unregistered"
REGISTERED_DIR = OUT / "registered_to_ep37"

# Keep the same physical object location selected by B390.5.3.6.1.
FIXED_OBJECT_OFFSET_LOCAL_MM = np.array([8.0, -2.0, 8.0], dtype=float)

SUCCESS_MIN_BOTH_CONTACT_FRAMES = 30
SUCCESS_MIN_LIFT_MM = 30.0


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def transform_source(source_text: str) -> str:
    """Convert the uploaded single-episode replay into a reusable function."""
    anchor = 'ROOT = Path("outputs/b386_mujoco/b386_9_84")'
    require(source_text.count(anchor) == 1, "ROOT_ANCHOR_MISMATCH")
    prefix, body = source_text.split(anchor, 1)
    body = anchor + body

    replacements = [
        (
            'OUT = Path("outputs/b390_mujoco/b390_3_pad_radius_3mm")',
            "OUT = Path(output_dir)",
        ),
        (
            "indices = np.flatnonzero(eps == 27)",
            "indices = np.flatnonzero(eps == int(episode_id))",
        ),
        (
            'print("EPISODE: 27")',
            'print("EPISODE:", int(episode_id))',
        ),
        (
            """OBJECT_OFFSET_LOCAL_MM = np.array(
    [0.0, 2.0, 0.0],
    dtype=float,
)""",
            """OBJECT_OFFSET_LOCAL_MM = np.asarray(object_offset_mm, dtype=float)
assert OBJECT_OFFSET_LOCAL_MM.shape == (3,)
assert np.isfinite(OBJECT_OFFSET_LOCAL_MM).all()""",
        ),
        (
            'print("B390.3 OFFSET LABEL: pad_only_y_pos2mm")',
            'print("B390.5.3.6.2 FIXED OBJECT OFFSET MM:", OBJECT_OFFSET_LOCAL_MM.tolist())',
        ),
        (
            '"stage": "B390.3_pad_only_y_pos2mm"',
            '"stage": "B390.5.3.6.2_fixed_object_joint_registration"',
        ),
        (
            '"episode": 27,',
            '"episode": int(episode_id),',
        ),
        (
            '"object_position_offset_local_mm": [0.0, 2.0, 0.0],',
            '"object_position_offset_local_mm": OBJECT_OFFSET_LOCAL_MM.tolist(),',
        ),
        (
            'report_path = OUT / "B390_3_3mm.json"',
            'report_path = OUT / f"EP{int(episode_id):02d}.json"',
        ),
    ]

    for old, new in replacements:
        count = body.count(old)
        require(count == 1, f"SOURCE_PATCH_ANCHOR_MISMATCH: {old[:70]!r} count={count}")
        body = body.replace(old, new, 1)

    table_pattern = """table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)"""
    require(body.count(table_pattern) == 1, "PARQUET_LOAD_ANCHOR_MISMATCH")
    body = body.replace(table_pattern, "table = table_cache", 1)

    q0_pattern = """q0 = np.asarray(act_to_mujoco(states[0], m), dtype=float)

assert q0.shape == (6,)
assert np.isfinite(q0).all()"""
    q0_replacement = """q0_raw = np.asarray(act_to_mujoco(states[0], m), dtype=float)
joint_offset_rad = np.asarray(joint_offset_rad, dtype=float)
assert joint_offset_rad.shape == (5,)
assert np.isfinite(joint_offset_rad).all()
q0 = q0_raw.copy()
q0[:5] += joint_offset_rad

assert q0.shape == (6,)
assert np.isfinite(q0).all()"""
    require(body.count(q0_pattern) == 1, "Q0_PATCH_ANCHOR_MISMATCH")
    body = body.replace(q0_pattern, q0_replacement, 1)

    ctrl_pattern = """ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert ctrl.shape == (6,)"""
    ctrl_replacement = """ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert ctrl.shape == (6,)
    # Apply the same constant arm-joint registration to every action frame.
    # Gripper target (index 5) is deliberately unchanged.
    ctrl[:5] += joint_offset_rad"""
    require(body.count(ctrl_pattern) == 1, "ACTION_PATCH_ANCHOR_MISMATCH")
    body = body.replace(ctrl_pattern, ctrl_replacement, 1)

    report_marker = 'report["gripper_collision_mode"] = "pad_only"'
    registration_metadata = """report["trajectory_registration"] = {
    "mode": "joint_space_initial_pose_alignment",
    "reference_episode": int(reference_episode),
    "joint_offset_rad_first5": joint_offset_rad.tolist(),
    "joint_offset_deg_first5": np.rad2deg(joint_offset_rad).tolist(),
    "q0_raw_rad": q0_raw.tolist(),
    "q0_registered_rad": q0.tolist(),
    "gripper_joint_offset_rad": 0.0,
    "object_world_pose_policy": "fixed_shared_object_local_offset",
}
"""
    require(body.count(report_marker) == 1, "REPORT_INSERT_MARKER_MISMATCH")
    body = body.replace(report_marker, registration_metadata + report_marker, 1)

    body = body.rstrip() + "\n\nreturn loaded\n"
    function = (
        "def run_episode(episode_id, object_offset_mm, joint_offset_rad, "
        "reference_episode, output_dir, table_cache):\n"
        + "".join(
            "    " + line if line.strip() else line
            for line in body.splitlines(keepends=True)
        )
    )
    generated = prefix + "\n\n" + function
    compile(generated, "<B390_5_3_6_2_replay_template>", "exec")
    return generated


def first_state_and_actions(table, episode_id: int):
    eps = np.asarray(table["episode_index"].to_numpy(), dtype=int)
    frames = np.asarray(table["frame_index"].to_numpy(), dtype=int)
    indices = np.flatnonzero(eps == int(episode_id))
    require(len(indices) > 0, f"EPISODE_NOT_FOUND: {episode_id}")
    indices = indices[np.argsort(frames[indices])]
    require(frames[indices[0]] == 0, f"FIRST_FRAME_NOT_ZERO: EP{episode_id:02d}")
    state0 = np.asarray(
        table["observation.state"][int(indices[0])].as_py(), dtype=float
    )
    actions = np.asarray(
        [table["action"][int(i)].as_py() for i in indices], dtype=float
    )
    require(state0.shape == (6,), f"STATE_SHAPE_EP{episode_id:02d}: {state0.shape}")
    require(actions.ndim == 2 and actions.shape[1] == 6,
            f"ACTION_SHAPE_EP{episode_id:02d}: {actions.shape}")
    require(np.isfinite(state0).all() and np.isfinite(actions).all(),
            f"NONFINITE_DATA_EP{episode_id:02d}")
    return state0, actions, frames[indices]


def metrics_from_report(report: dict) -> dict:
    pad = report.get("pad_contact_frames", {})
    both = int(pad.get("both", 0))
    lift = float(report.get("object_lift_mm", 0.0))
    latched = bool(report.get("gripper_latched", False))
    finite = bool(report.get("finite", False))
    frames = int(report.get("frames_executed", 0))
    nonpad = int(report.get("nonpad_jaw_contact_frames", 0))
    slip = float(report.get("max_relative_slip_mm", 1.0e9))
    force = float(report.get("max_normal_force_N", 1.0e9))
    success = (
        finite
        and frames == 359
        and latched
        and both >= SUCCESS_MIN_BOTH_CONTACT_FRAMES
        and lift >= SUCCESS_MIN_LIFT_MM
        and nonpad == 0
    )
    return {
        "success": success,
        "latched": latched,
        "frames": frames,
        "both_pad_contact_frames": both,
        "object_lift_mm": lift,
        "max_relative_slip_mm": slip,
        "max_normal_force_N": force,
        "nonpad_jaw_contact_frames": nonpad,
        "finite": finite,
        "object_start": report.get("object_start"),
        "object_position_offset_local_mm": report.get(
            "object_position_offset_local_mm"
        ),
    }


def run_set(run_episode, table_cache, offsets, destination, label):
    destination.mkdir(parents=True, exist_ok=True)
    results = {}
    for episode in EPISODES:
        episode_dir = destination / f"EP{episode:02d}"
        report = run_episode(
            episode_id=episode,
            object_offset_mm=FIXED_OBJECT_OFFSET_LOCAL_MM,
            joint_offset_rad=offsets[episode],
            reference_episode=REFERENCE_EPISODE,
            output_dir=episode_dir,
            table_cache=table_cache,
        )
        results[str(episode)] = metrics_from_report(report)
        print(
            f"{label} EP{episode:02d}: "
            f"SUCCESS={results[str(episode)]['success']} "
            f"LATCH={results[str(episode)]['latched']} "
            f"BOTH={results[str(episode)]['both_pad_contact_frames']} "
            f"LIFT={results[str(episode)]['object_lift_mm']:.3f}mm"
        )
    return results


def main():
    require(
        os.environ.get("ACTIVE_SCALE") == "0.0",
        "ACTIVE_SCALE_MUST_BE_EXACTLY_0.0",
    )
    require(REFERENCE_EPISODE in EPISODES, "REFERENCE_EPISODE_NOT_IN_SET")
    require(SOURCE.is_file(), f"BASE_SOURCE_NOT_FOUND: {SOURCE}")
    require(SCENE.is_file(), f"SCENE_NOT_FOUND: {SCENE}")
    require(DATA.is_file(), f"DATA_NOT_FOUND: {DATA}")

    scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
    require(scene_hash == EXPECTED_SCENE_HASH, "SCENE_HASH_MISMATCH")
    os.environ["B386_EXPECTED_HASH"] = EXPECTED_SCENE_HASH

    OUT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(BASELINE_DIR, ignore_errors=True)
    shutil.rmtree(REGISTERED_DIR, ignore_errors=True)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    REGISTERED_DIR.mkdir(parents=True, exist_ok=True)

    source_text = SOURCE.read_text(encoding="utf-8")
    source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    generated = transform_source(source_text)
    generated_path = OUT / "B390_5_3_6_2_generated_replay_template.py"
    generated_path.write_text(generated, encoding="utf-8")

    namespace = {"__name__": "__b390_5_3_6_2_replay_template__"}
    exec(compile(generated, str(SOURCE), "exec"), namespace)
    run_episode = namespace["run_episode"]

    # Import adapter separately for main-thread pose conversion.
    adapter_dir = str(Path("outputs/b379_mujoco").resolve())
    if adapter_dir not in sys.path:
        sys.path.insert(0, adapter_dir)
    from b379_act_sim_adapter import act_to_mujoco

    table_cache = pq.read_table(
        DATA,
        columns=["episode_index", "frame_index", "observation.state", "action"],
    )
    model = mujoco.MjModel.from_xml_path(str(SCENE))

    starts = {}
    frame_counts = {}
    raw_action_targets = {}
    joint_names = [
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll",
    ]
    joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in joint_names
    ]
    require(all(jid >= 0 for jid in joint_ids), "REGISTRATION_JOINT_NOT_FOUND")

    for episode in EPISODES:
        state0, actions, frame_ids = first_state_and_actions(table_cache, episode)
        q0 = np.asarray(act_to_mujoco(state0, model), dtype=float)
        require(q0.shape == (6,) and np.isfinite(q0).all(),
                f"INVALID_MUJOCO_Q0_EP{episode:02d}")
        targets = np.asarray(
            [act_to_mujoco(action, model) for action in actions],
            dtype=float,
        )
        require(targets.shape == (359, 6) and np.isfinite(targets).all(),
                f"INVALID_ACTION_TARGETS_EP{episode:02d}")
        starts[episode] = q0
        raw_action_targets[episode] = targets
        frame_counts[episode] = int(len(frame_ids))

    require(all(n == 359 for n in frame_counts.values()),
            f"EXPECTED_359_FRAMES_EACH: {frame_counts}")

    reference_q0 = starts[REFERENCE_EPISODE].copy()
    offsets = {}
    registration_rows = []

    # Align only the five arm joints. Never shift the gripper joint.
    for episode in EPISODES:
        delta = reference_q0[:5] - starts[episode][:5]
        offsets[episode] = delta
        registered_q0 = starts[episode].copy()
        registered_q0[:5] += delta
        registered_q0[5] = starts[episode][5]
        alignment_error = float(
            np.max(np.abs(registered_q0[:5] - reference_q0[:5]))
        )
        require(alignment_error < 1e-10,
                f"REGISTRATION_START_POSE_MISMATCH_EP{episode:02d}")
        registered_targets = raw_action_targets[episode].copy()
        registered_targets[:, :5] += delta
        joint_range_audit = {}
        for joint_index, joint_id in enumerate(joint_ids):
            if bool(model.jnt_limited[joint_id]):
                low, high = model.jnt_range[joint_id].tolist()
                values = registered_targets[:, joint_index]
                violations = int(np.count_nonzero((values < low) | (values > high)))
                joint_range_audit[joint_names[joint_index]] = {
                    "range_rad": [float(low), float(high)],
                    "target_min_rad": float(np.min(values)),
                    "target_max_rad": float(np.max(values)),
                    "out_of_range_frames": violations,
                }
            else:
                joint_range_audit[joint_names[joint_index]] = {
                    "limited": False,
                    "out_of_range_frames": 0,
                }

        registration_rows.append({
            "episode": episode,
            "reference_episode": REFERENCE_EPISODE,
            "raw_q0_rad": starts[episode].tolist(),
            "joint_offset_rad_first5": delta.tolist(),
            "joint_offset_deg_first5": np.rad2deg(delta).tolist(),
            "registered_q0_rad": registered_q0.tolist(),
            "registered_arm_start_error_rad": alignment_error,
            "gripper_joint_unchanged": True,
            "joint_range_audit": joint_range_audit,
            "frames": frame_counts[episode],
        })

    print("========== B390.5.3.6.2 TRAJECTORY REGISTRATION ==========")
    print("EPISODES:", EPISODES)
    print("REFERENCE_EPISODE:", REFERENCE_EPISODE)
    print("SCENE_HASH: PASS")
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("FIXED_OBJECT_OFFSET_LOCAL_MM:",
          FIXED_OBJECT_OFFSET_LOCAL_MM.tolist())
    print("REGISTRATION_MODE: JOINT_SPACE_INITIAL_POSE_ALIGNMENT")
    print("GRIPPER_JOINT: UNCHANGED")
    print("\n========== REGISTRATION OFFSETS ==========")
    for row in registration_rows:
        violations = sum(
            int(v.get("out_of_range_frames", 0))
            for v in row["joint_range_audit"].values()
        )
        print(
            f"EP{row['episode']:02d}: "
            f"OFFSET_DEG={np.round(row['joint_offset_deg_first5'], 4).tolist()} "
            f"START_ERROR_RAD={row['registered_arm_start_error_rad']:.3e} "
            f"JOINT_RANGE_VIOLATIONS={violations}"
        )

    start_time = time.time()

    print("\n========== BASELINE: ORIGINAL FIVE TRAJECTORIES ==========")
    zero_offsets = {ep: np.zeros(5, dtype=float) for ep in EPISODES}
    baseline = run_set(
        run_episode, table_cache, zero_offsets, BASELINE_DIR, "BASELINE"
    )

    print("\n========== REGISTERED: COMMON EP37 ARM START POSE ==========")
    registered = run_set(
        run_episode, table_cache, offsets, REGISTERED_DIR, "REGISTERED"
    )

    expected_offset = FIXED_OBJECT_OFFSET_LOCAL_MM.tolist()
    for group_name, group in [("baseline", baseline), ("registered", registered)]:
        for episode, metrics in group.items():
            require(
                np.allclose(
                    metrics["object_position_offset_local_mm"],
                    expected_offset,
                    atol=1e-12,
                ),
                f"OBJECT_OFFSET_NOT_SHARED: {group_name} EP{episode}",
            )

    baseline_successes = sum(int(v["success"]) for v in baseline.values())
    registered_successes = sum(int(v["success"]) for v in registered.values())

    summary = {
        "stage": "B390.5.3.6.2",
        "registration_mode": "joint_space_initial_pose_alignment",
        "episodes": EPISODES,
        "reference_episode": REFERENCE_EPISODE,
        "scene_hash": scene_hash,
        "source_sha256": source_hash,
        "active_scale": 0.0,
        "fixed_object_offset_local_mm": expected_offset,
        "registration": registration_rows,
        "success_definition": {
            "finite": True,
            "frames_executed": 359,
            "gripper_latched": True,
            "both_pad_contact_frames_min": SUCCESS_MIN_BOTH_CONTACT_FRAMES,
            "object_lift_mm_min": SUCCESS_MIN_LIFT_MM,
            "nonpad_jaw_contact_frames": 0,
        },
        "baseline": baseline,
        "registered": registered,
        "baseline_success_count": baseline_successes,
        "registered_success_count": registered_successes,
        "success_count_delta": registered_successes - baseline_successes,
        "same_object_offset_all_episodes": True,
        "gripper_joint_shifted": False,
        "original_source_modified": False,
        "original_xml_modified": False,
        "act_data_modified": False,
        "real_robot_connection": False,
        "torque_enable": False,
        "ppo_training": False,
        "elapsed_seconds": round(time.time() - start_time, 2),
    }

    summary_path = OUT / "B390_5_3_6_2_trajectory_registration.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_path = OUT / "B390_5_3_6_2_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "joint_offset_deg_first5",
            "baseline_success", "baseline_latch", "baseline_both_frames",
            "baseline_lift_mm", "registered_success", "registered_latch",
            "registered_both_frames", "registered_lift_mm",
            "registered_slip_mm",
        ])
        for row in registration_rows:
            ep = str(row["episode"])
            b = baseline[ep]
            r = registered[ep]
            writer.writerow([
                row["episode"],
                json.dumps(row["joint_offset_deg_first5"]),
                b["success"], b["latched"], b["both_pad_contact_frames"],
                b["object_lift_mm"], r["success"], r["latched"],
                r["both_pad_contact_frames"], r["object_lift_mm"],
                r["max_relative_slip_mm"],
            ])

    print("\n========== B390.5.3.6.2 FINAL ==========")
    print("BASELINE_SUCCESS:", f"{baseline_successes}/5")
    print("REGISTERED_SUCCESS:", f"{registered_successes}/5")
    print("SUCCESS_DELTA:", registered_successes - baseline_successes)
    for episode in EPISODES:
        b = baseline[str(episode)]
        r = registered[str(episode)]
        print(
            f"EP{episode:02d}: "
            f"BASE={int(b['success'])}({b['object_lift_mm']:.2f}mm) -> "
            f"REG={int(r['success'])}({r['object_lift_mm']:.2f}mm), "
            f"BOTH={r['both_pad_contact_frames']}, "
            f"SLIP={r['max_relative_slip_mm']:.2f}mm"
        )
    print("SUMMARY:", summary_path)
    print("COMPARISON_CSV:", csv_path)
    print("GENERATED_TEMPLATE:", generated_path)
    print("FIXED_OBJECT_OFFSET_ALL_EPISODES: PASS")
    print("REGISTERED_ARM_START_POSE: PASS")
    print("GRIPPER_JOINT_UNCHANGED: PASS")
    print("ORIGINAL_SOURCE_MODIFIED: NO")
    print("ORIGINAL_XML_MODIFIED: NO")
    print("ACT_DATA_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("PPO_TRAINING: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B390_5_3_6_2_COMPLETE")


if __name__ == "__main__":
    main()
