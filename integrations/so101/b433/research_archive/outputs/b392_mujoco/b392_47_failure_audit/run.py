import os
import json
import itertools
import importlib.util
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_47_failure_audit"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / (
    "b392_mujoco/b392_46_joint_geometry/run.py"
)

# Reuse definitions without executing B392.46's main search.
source_text = SOURCE.read_text()
marker = "xs = [-4, -2, 0, 2, 4]"

assert source_text.count(marker) == 1

namespace = {
    "__name__": "b392_47_imported",
    "__file__": str(SOURCE),
}

exec(
    compile(
        source_text.split(marker)[0],
        str(SOURCE),
        "exec"
    ),
    namespace
)

forward = namespace["forward"]
contacts = namespace["contacts"]
penetration = namespace["penetration"]

base_q = namespace["base_q"]
m = namespace["m"]
jids = namespace["jids"]

xs = [-4, -2, 0, 2, 4]
ys = [-5, -4.5, -4, -3.5, -3]
zs = [-6, -3, 0, 3, 6]
ws = [-4, -2, 0, 2, 4]

stats = {
    "total": 0,
    "open_penetration_fail": 0,
    "open_clear": 0,
    "closure_blocked": 0,
    "dual_contact_found": 0,
    "opposing_normal_found": 0,
    "opposite_y_faces_found": 0,
    "fully_valid": 0,
}

near_misses = []
valid = []

def evaluate(shift, wrist_offset):
    q = base_q.copy()
    q[4] += wrist_offset
    q[5] = 45.0

    if m.jnt_limited[jids[4]]:
        lo, hi = np.rad2deg(
            m.jnt_range[jids[4]]
        )
        if not lo <= q[4] <= hi:
            return {
                "status": "WRIST_LIMIT"
            }

    forward(q, shift)

    open_pen = penetration(contacts())

    result = {
        "shift_local_mm": list(shift),
        "wrist_offset_deg": float(wrist_offset),
        "open_pen_mm": float(open_pen),
        "first_both_deg": None,
        "first_blocker_deg": None,
        "best_normal_dot": None,
        "best_height_difference_mm": None,
        "opposite_y_faces": False,
        "status": None,
    }

    if open_pen > 0.05:
        result["status"] = "OPEN_PENETRATION"
        return result

    first_blocker = None
    first_both = None
    opposing = False
    face_match = False
    best_dot = None
    best_height = None

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):
        q[5] = float(angle)
        forward(q, shift)

        cs = contacts()
        pen = penetration(cs)

        if pen > 0.5:
            first_blocker = float(angle)
            break

        fixed = [
            c for c in cs
            if c["category"] == "FIXED"
        ]
        moving = [
            c for c in cs
            if c["category"] == "MOVING"
        ]

        if not fixed or not moving:
            continue

        if first_both is None:
            first_both = float(angle)

        for f, v in itertools.product(
            fixed, moving
        ):
            fn = np.asarray(f["normal_local"])
            vn = np.asarray(v["normal_local"])

            dot = float(np.dot(fn, vn))

            fp = np.asarray(
                f["position_local_mm"]
            )
            vp = np.asarray(
                v["position_local_mm"]
            )

            height = float(
                abs(fp[2] - vp[2])
            )

            if best_dot is None or dot < best_dot:
                best_dot = dot
                best_height = height

            if dot <= -0.8:
                opposing = True

                face_ok = (
                    abs(fp[1] + 17.5) <= 1.0
                    and abs(vp[1] - 17.5) <= 1.0
                    and -29.5 < fp[0] < 29.5
                    and -29.5 < vp[0] < 29.5
                )

                if face_ok:
                    face_match = True
                    result["first_both_deg"] = float(angle)
                    result["best_normal_dot"] = dot
                    result["best_height_difference_mm"] = height
                    result["opposite_y_faces"] = True
                    result["status"] = "VALID"
                    return result

    result["first_both_deg"] = first_both
    result["first_blocker_deg"] = first_blocker
    result["best_normal_dot"] = best_dot
    result["best_height_difference_mm"] = best_height
    result["opposite_y_faces"] = face_match

    if first_blocker is not None:
        result["status"] = "CLOSURE_BLOCKED"
    elif first_both is None:
        result["status"] = "NO_DUAL_CONTACT"
    elif not opposing:
        result["status"] = "NORMAL_MISMATCH"
    else:
        result["status"] = "FACE_MISMATCH"

    return result

results = []

print("=" * 72)
print("B392.47 FAILURE DISTRIBUTION AUDIT")
print("=" * 72)

for x, y, z, w in itertools.product(
    xs, ys, zs, ws
):
    r = evaluate([x, y, z], w)
    results.append(r)

from collections import Counter

counts = Counter(
    r["status"] for r in results
)

open_clear = [
    r for r in results
    if r.get("open_pen_mm", float("inf")) <= 0.05
]

dual = [
    r for r in open_clear
    if r["first_both_deg"] is not None
]

near_misses = sorted(
    [
        r for r in open_clear
        if r["first_both_deg"] is not None
    ],
    key=lambda r: (
        0 if r["best_normal_dot"] is not None
             and r["best_normal_dot"] <= -0.8
        else 1,
        abs(r["best_normal_dot"] + 1)
        if r["best_normal_dot"] is not None
        else 2,
        r["best_height_difference_mm"]
        if r["best_height_difference_mm"] is not None
        else 999
    )
)

output = OUT / "B392_47_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.47",
            "total": len(results),
            "status_counts": dict(counts),
            "open_clear_count": len(open_clear),
            "dual_contact_count": len(dual),
            "near_misses": near_misses[:20],
            "results": results,
            "static_audit_only": True,
            "ik_verified": False,
            "dynamic_grasp_verified": False,
            "active_scale": 0.0,
            "hardware_connected": False,
            "torque_enable": False
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== FAILURE DISTRIBUTION ==========")

for status, count in sorted(
    counts.items(),
    key=lambda x: -x[1]
):
    print(f"{status}: {count}")

print("\n========== TOP NEAR MISSES ==========")

for i, r in enumerate(near_misses[:10], 1):
    print(
        f"NEAR_{i}:",
        "SHIFT=", r["shift_local_mm"],
        "WRIST_OFFSET=", r["wrist_offset_deg"],
        "OPEN_PEN=", round(r["open_pen_mm"], 4),
        "BOTH=", r["first_both_deg"],
        "BLOCKER=", r["first_blocker_deg"],
        "DOT=", r["best_normal_dot"],
        "Z_DIFF=", r["best_height_difference_mm"],
        "STATUS=", r["status"]
    )

print("\n========== SUMMARY ==========")
print("TOTAL:", len(results))
print("OPEN_CLEAR_COUNT:", len(open_clear))
print("DUAL_CONTACT_COUNT:", len(dual))
print("VALID_COUNT:", counts.get("VALID", 0))
print("STATIC_AUDIT_ONLY: True")
print("IK_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.47 COMPLETE")
