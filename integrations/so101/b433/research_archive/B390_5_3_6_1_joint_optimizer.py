#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B390.5.3.6.1 — Five-trajectory shared-object-coordinate optimizer.

Run from the SO101-ACT-Residual-PPO repository root:
    export ACTIVE_SCALE=0.0
    python B390_5_3_6_1_joint_optimizer.py

Offline MuJoCo replay only. No real-robot connection, torque enable,
PPO training, source ACT data modification, or XML modification.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import itertools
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
OUT = Path("outputs/b390_mujoco/b390_5_3_6_1_joint_optimizer")
TMP = OUT / "_trial_reports"
BEST_REPORTS = OUT / "best_shared_coordinate_reports"

# Shared object-local offsets, measured from the original XML object pose.
BASE_OFFSET_MM = np.array([0.0, 2.0, 0.0], dtype=float)

# Coarse search: 27 common coordinates.
COARSE_DX = [-12.0, 0.0, 12.0]
COARSE_DY = [-12.0, 0.0, 12.0]
COARSE_DZ = [-6.0, 0.0, 6.0]

# Fine search around the best coarse candidate.
FINE_DX = [-4.0, 0.0, 4.0]
FINE_DY = [-4.0, 0.0, 4.0]
FINE_DZ = [-2.0, 0.0, 2.0]

SUCCESS_MIN_BOTH_CONTACT_FRAMES = 30
SUCCESS_MIN_LIFT_MM = 30.0


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def transform_source(source_text: str) -> str:
    """Turn the single-episode replay source into a reusable function."""
    anchor = 'ROOT = Path("outputs/b386_mujoco/b386_9_84")'
    require(source_text.count(anchor) == 1, "ROOT_ANCHOR_MISMATCH")
    prefix, body = source_text.split(anchor, 1)
    body = anchor + body

    replacements = [
        (
            'OUT = Path("outputs/b390_mujoco/b390_3_pad_radius_3mm")',
            'OUT = Path(output_dir)',
            1,
        ),
        (
            'indices = np.flatnonzero(eps == 27)',
            'indices = np.flatnonzero(eps == int(episode_id))',
            1,
        ),
        (
            'print("EPISODE: 27")',
            'print("EPISODE:", int(episode_id))',
            1,
        ),
        (
            """OBJECT_OFFSET_LOCAL_MM = np.array(
    [0.0, 2.0, 0.0],
    dtype=float,
)""",
            """OBJECT_OFFSET_LOCAL_MM = np.asarray(object_offset_mm, dtype=float)
assert OBJECT_OFFSET_LOCAL_MM.shape == (3,)
assert np.isfinite(OBJECT_OFFSET_LOCAL_MM).all()""",
            1,
        ),
        (
            'print("B390.3 OFFSET LABEL: pad_only_y_pos2mm")',
            'print("B390.5.3.6.1 SHARED OFFSET MM:", OBJECT_OFFSET_LOCAL_MM.tolist())',
            1,
        ),
        (
            '"stage": "B390.3_pad_only_y_pos2mm"',
            '"stage": "B390.5.3.6.1_shared_object_coordinate"',
            1,
        ),
        (
            '"episode": 27,',
            '"episode": int(episode_id),',
            1,
        ),
        (
            '"object_position_offset_local_mm": [0.0, 2.0, 0.0],',
            '"object_position_offset_local_mm": OBJECT_OFFSET_LOCAL_MM.tolist(),',
            1,
        ),
        (
            'report_path = OUT / "B390_3_3mm.json"',
            'report_path = OUT / f"EP{int(episode_id):02d}.json"',
            1,
        ),
    ]

    for old, new, expected_count in replacements:
        count = body.count(old)
        require(
            count == expected_count,
            f"SOURCE_PATCH_ANCHOR_MISMATCH: {old[:65]!r} count={count}",
        )
        body = body.replace(old, new, expected_count)

    # Load the parquet table once and reuse it for every replay.
    table_pattern = (
        "table = pq.read_table(\n"
        "    DATA,\n"
        "    columns=[\n"
        '        "episode_index",\n'
        '        "frame_index",\n'
        '        "observation.state",\n'
        '        "action",\n'
        "    ],\n"
        ")"
    )
    require(body.count(table_pattern) == 1, "PARQUET_LOAD_ANCHOR_MISMATCH")
    body = body.replace(table_pattern, "table = table_cache", 1)

    # Return the report after the source's JSON write/read validation.
    body = body.rstrip() + "\n\nreturn loaded\n"
    function = (
        "def run_episode(episode_id, object_offset_mm, output_dir, table_cache):\n"
        + "".join(
            "    " + line if line.strip() else line
            for line in body.splitlines(keepends=True)
        )
    )
    generated = prefix + "\n\n" + function
    compile(generated, "<B390_5_3_6_1_replay_template>", "exec")
    return generated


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
    }


def candidate_rank(candidate: dict) -> tuple:
    rows = list(candidate["episodes"].values())
    successes = sum(int(r["success"]) for r in rows)
    latches = sum(int(r["latched"]) for r in rows)
    both = [r["both_pad_contact_frames"] for r in rows]
    lifts = [r["object_lift_mm"] for r in rows]
    slips = [r["max_relative_slip_mm"] for r in rows]
    forces = [r["max_normal_force_N"] for r in rows]
    nonpad = sum(r["nonpad_jaw_contact_frames"] for r in rows)

    # Prioritize all-trajectory success and the weakest trajectory.
    return (
        successes,
        latches,
        min(both),
        sum(both),
        min(lifts),
        float(np.mean(lifts)),
        -nonpad,
        -float(np.mean(slips)),
        -float(np.mean(forces)),
    )


def run_candidate(run_episode, table_cache, offset_mm, label):
    candidate_dir = TMP / label
    shutil.rmtree(candidate_dir, ignore_errors=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    candidate = {
        "label": label,
        "shared_object_offset_local_mm": [float(x) for x in offset_mm],
        "episodes": {},
    }

    for episode in EPISODES:
        episode_out = candidate_dir / f"EP{episode:02d}"
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            report = run_episode(
                episode_id=episode,
                object_offset_mm=np.asarray(offset_mm, dtype=float),
                output_dir=episode_out,
                table_cache=table_cache,
            )
        candidate["episodes"][str(episode)] = metrics_from_report(report)

    shutil.rmtree(candidate_dir, ignore_errors=True)
    return candidate


def main():
    require(
        os.environ.get("ACTIVE_SCALE") == "0.0",
        "ACTIVE_SCALE_MUST_BE_EXACTLY_0.0",
    )
    os.environ.setdefault("B386_EXPECTED_HASH", EXPECTED_SCENE_HASH)

    require(SOURCE.is_file(), f"BASE_SOURCE_NOT_FOUND: {SOURCE}")
    require(SCENE.is_file(), f"SCENE_NOT_FOUND: {SCENE}")
    require(DATA.is_file(), f"DATA_NOT_FOUND: {DATA}")

    scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
    require(scene_hash == EXPECTED_SCENE_HASH, "SCENE_HASH_MISMATCH")

    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    print("========== B390.5.3.6.1 SHARED-COORDINATE OPTIMIZER ==========")
    print("EPISODES:", EPISODES)
    print("SCENE_HASH: PASS")
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("BASE_OFFSET_MM:", BASE_OFFSET_MM.tolist())
    print("COARSE_GRID: 27 candidates")
    print("FINE_GRID: up to 27 candidates")

    source_text = SOURCE.read_text(encoding="utf-8")
    generated = transform_source(source_text)
    namespace = {"__name__": "__b390_replay_template__"}
    exec(compile(generated, str(SOURCE), "exec"), namespace)
    run_episode = namespace["run_episode"]

    columns = ["episode_index", "frame_index", "observation.state", "action"]
    table_cache = pq.read_table(DATA, columns=columns)

    all_candidates = []
    seen = set()
    trial_index = 0
    start_time = time.time()

    coarse_offsets = [
        BASE_OFFSET_MM + np.array([dx, dy, dz], dtype=float)
        for dx, dy, dz in itertools.product(
            COARSE_DX, COARSE_DY, COARSE_DZ
        )
    ]

    print("\n========== STAGE 1: COARSE SHARED COORDINATE SEARCH ==========")
    for offset in coarse_offsets:
        key = tuple(round(float(v), 4) for v in offset)
        if key in seen:
            continue
        seen.add(key)
        trial_index += 1
        label = f"coarse_{trial_index:03d}"
        candidate = run_candidate(run_episode, table_cache, offset, label)
        all_candidates.append(candidate)
        rank = candidate_rank(candidate)
        print(
            f"[{trial_index:02d}/54] OFFSET={list(key)} "
            f"SUCCESS={rank[0]}/5 LATCH={rank[1]}/5 "
            f"MIN_BOTH={rank[2]} MIN_LIFT={rank[4]:.2f}mm"
        )

    best_coarse = max(all_candidates, key=candidate_rank)
    center = np.asarray(
        best_coarse["shared_object_offset_local_mm"], dtype=float
    )

    print("\nBEST COARSE OFFSET:", center.tolist())
    print(
        "BEST COARSE SUCCESS:",
        sum(int(r["success"]) for r in best_coarse["episodes"].values()),
        "/5",
    )

    print("\n========== STAGE 2: FINE SHARED COORDINATE SEARCH ==========")
    fine_offsets = [
        center + np.array([dx, dy, dz], dtype=float)
        for dx, dy, dz in itertools.product(
            FINE_DX, FINE_DY, FINE_DZ
        )
    ]
    for offset in fine_offsets:
        key = tuple(round(float(v), 4) for v in offset)
        if key in seen:
            continue
        seen.add(key)
        trial_index += 1
        label = f"fine_{trial_index:03d}"
        candidate = run_candidate(run_episode, table_cache, offset, label)
        all_candidates.append(candidate)
        rank = candidate_rank(candidate)
        print(
            f"[{trial_index:02d}/54] OFFSET={list(key)} "
            f"SUCCESS={rank[0]}/5 LATCH={rank[1]}/5 "
            f"MIN_BOTH={rank[2]} MIN_LIFT={rank[4]:.2f}mm"
        )

    all_candidates.sort(key=candidate_rank, reverse=True)
    best = all_candidates[0]
    best_offset = np.asarray(
        best["shared_object_offset_local_mm"], dtype=float
    )

    # Keep detailed replay JSON only for the best common coordinate.
    shutil.rmtree(BEST_REPORTS, ignore_errors=True)
    BEST_REPORTS.mkdir(parents=True, exist_ok=True)
    print("\n========== REPLAY BEST SHARED COORDINATE ==========")
    for episode in EPISODES:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            run_episode(
                episode_id=episode,
                object_offset_mm=best_offset,
                output_dir=BEST_REPORTS,
                table_cache=table_cache,
            )
        print(f"EP{episode:02d}: REPORT SAVED")

    summary = {
        "stage": "B390.5.3.6.1",
        "episodes": EPISODES,
        "scene_hash": scene_hash,
        "active_scale": 0.0,
        "base_offset_local_mm": BASE_OFFSET_MM.tolist(),
        "best_shared_object_offset_local_mm": best_offset.tolist(),
        "best_candidate": best,
        "candidate_count": len(all_candidates),
        "success_definition": {
            "finite": True,
            "frames_executed": 359,
            "gripper_latched": True,
            "both_pad_contact_frames_min": SUCCESS_MIN_BOTH_CONTACT_FRAMES,
            "object_lift_mm_min": SUCCESS_MIN_LIFT_MM,
            "nonpad_jaw_contact_frames": 0,
        },
        "top_10_candidates": all_candidates[:10],
        "original_source_modified": False,
        "original_xml_modified": False,
        "act_data_modified": False,
        "real_robot_connection": False,
        "torque_enable": False,
        "ppo_training": False,
        "elapsed_seconds": round(time.time() - start_time, 2),
    }

    summary_path = OUT / "B390_5_3_6_1_joint_optimization.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_path = OUT / "B390_5_3_6_1_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "offset_x_mm", "offset_y_mm", "offset_z_mm",
            "success_count", "latch_count", "min_both_contact_frames",
            "min_lift_mm", "mean_lift_mm", "mean_slip_mm",
        ])
        for rank_no, candidate in enumerate(all_candidates, 1):
            rows = list(candidate["episodes"].values())
            writer.writerow([
                rank_no,
                *candidate["shared_object_offset_local_mm"],
                sum(int(r["success"]) for r in rows),
                sum(int(r["latched"]) for r in rows),
                min(r["both_pad_contact_frames"] for r in rows),
                min(r["object_lift_mm"] for r in rows),
                float(np.mean([r["object_lift_mm"] for r in rows])),
                float(np.mean([r["max_relative_slip_mm"] for r in rows])),
            ])

    successes = sum(int(r["success"]) for r in best["episodes"].values())
    print("\n========== B390.5.3.6.1 FINAL ==========")
    print("CANDIDATES:", len(all_candidates))
    print("BEST_SHARED_OBJECT_OFFSET_LOCAL_MM:", best_offset.tolist())
    print("BEST_SUCCESS:", f"{successes}/5")
    for episode in EPISODES:
        r = best["episodes"][str(episode)]
        print(
            f"EP{episode:02d}: SUCCESS={r['success']} "
            f"LATCH={r['latched']} BOTH={r['both_pad_contact_frames']} "
            f"LIFT={r['object_lift_mm']:.3f}mm "
            f"SLIP={r['max_relative_slip_mm']:.3f}mm"
        )
    print("SUMMARY:", summary_path)
    print("CANDIDATES_CSV:", csv_path)
    print("BEST_REPORTS:", BEST_REPORTS)
    print("ORIGINAL_SOURCE_MODIFIED: NO")
    print("ORIGINAL_XML_MODIFIED: NO")
    print("ACT_DATA_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("PPO_TRAINING: NO")
    print("ACTIVE_SCALE: 0.0")
    print("B390_5_3_6_1_COMPLETE")


if __name__ == "__main__":
    main()
