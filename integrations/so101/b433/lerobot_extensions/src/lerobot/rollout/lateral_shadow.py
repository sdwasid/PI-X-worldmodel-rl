"""Lateral correction trigger + pure shadow logging.

Design:
- compute_lateral_shadow_candidate(): stateful trigger calculation only.
- log_lateral_shadow(): CSV logging only when a precomputed result is supplied.
- For backward compatibility, log_lateral_shadow(act) may compute internally.
- This module never dispatches robot commands.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np


LATERAL_SHADOW_CANDIDATE = np.asarray(
    [
        +0.830,
        -4.345,
        +0.479,
        +2.444,
        -2.429,
        0.000,
    ],
    dtype=np.float32,
)

LATERAL_LOG_PATH = Path(
    "outputs/rl_shadow/lateral_shadow_actions.csv"
)

GRIPPER_TRIGGER_THRESHOLD = 52.5
TRIGGER_WINDOW_FRAMES = 15
RAMP_FRAMES = 5


_prev_gripper = None
_triggered_once = False
_trigger_frame_age = None


def reset_lateral_shadow_state() -> None:
    """Reset trigger state. Intended for a new rollout/test episode."""
    global _prev_gripper
    global _triggered_once
    global _trigger_frame_age

    _prev_gripper = None
    _triggered_once = False
    _trigger_frame_age = None


def _validate_act_action(act_action) -> np.ndarray:
    act = np.asarray(act_action, dtype=np.float32)

    if act.shape != (6,):
        raise ValueError(
            f"Expected ACT action shape (6,), got {act.shape}"
        )

    if not np.isfinite(act).all():
        raise ValueError("ACT action contains NaN or Inf")

    return act


def compute_lateral_shadow_candidate(act_action):
    """Compute this frame's lateral shadow candidate.

    Returns a dict containing trigger metadata and shadow_candidate.
    This function does NOT write files and does NOT modify robot actions.
    """
    global _prev_gripper
    global _triggered_once
    global _trigger_frame_age

    act = _validate_act_action(act_action)

    candidate = LATERAL_SHADOW_CANDIDATE.copy()

    if candidate.shape != (6,):
        raise RuntimeError("Invalid lateral candidate shape")

    if not np.isfinite(candidate).all():
        raise RuntimeError("Lateral candidate contains NaN or Inf")

    gripper = float(act[5])

    trigger_crossing = False

    if (
        not _triggered_once
        and _prev_gripper is not None
        and _prev_gripper > GRIPPER_TRIGGER_THRESHOLD
        and gripper <= GRIPPER_TRIGGER_THRESHOLD
    ):
        trigger_crossing = True
        _triggered_once = True
        _trigger_frame_age = 0

    trigger_active = False
    ramp = 0.0

    if _trigger_frame_age is not None:
        if _trigger_frame_age < TRIGGER_WINDOW_FRAMES:
            trigger_active = True
            ramp = min(
                1.0,
                (_trigger_frame_age + 1) / float(RAMP_FRAMES),
            )

        _trigger_frame_age += 1

    shadow_candidate = (
        candidate * ramp
        if trigger_active
        else np.zeros_like(candidate)
    )

    _prev_gripper = gripper

    return {
        "act": act,
        "trigger_crossing": bool(trigger_crossing),
        "trigger_active": bool(trigger_active),
        "trigger_ramp": float(ramp),
        "lateral_candidate": candidate,
        "shadow_candidate": shadow_candidate,
    }


def log_lateral_shadow(act_action, result=None) -> None:
    """Write lateral shadow information to CSV.

    If result is supplied, this function performs logging only.
    If omitted, it computes a result for backward compatibility.

    Return value is always None.
    """
    act = _validate_act_action(act_action)

    if result is None:
        result = compute_lateral_shadow_candidate(act)

    shadow_candidate = np.asarray(
        result["shadow_candidate"],
        dtype=np.float32,
    )
    candidate = np.asarray(
        result["lateral_candidate"],
        dtype=np.float32,
    )

    if shadow_candidate.shape != (6,):
        raise ValueError("Invalid shadow candidate shape")

    if candidate.shape != (6,):
        raise ValueError("Invalid lateral candidate shape")

    if not np.isfinite(shadow_candidate).all():
        raise ValueError("Shadow candidate contains NaN or Inf")

    if not np.isfinite(candidate).all():
        raise ValueError("Lateral candidate contains NaN or Inf")

    LATERAL_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_file = not LATERAL_LOG_PATH.exists()

    with LATERAL_LOG_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        if new_file:
            writer.writerow(
                [
                    "timestamp",
                    *[f"act_{i}" for i in range(6)],
                    "trigger_crossing",
                    "trigger_active",
                    "trigger_ramp",
                    *[
                        f"lateral_candidate_{i}"
                        for i in range(6)
                    ],
                    *[
                        f"shadow_candidate_{i}"
                        for i in range(6)
                    ],
                ]
            )

        writer.writerow(
            [
                time.time(),
                *act.tolist(),
                int(result["trigger_crossing"]),
                int(result["trigger_active"]),
                float(result["trigger_ramp"]),
                *candidate.tolist(),
                *shadow_candidate.tolist(),
            ]
        )

    return None
