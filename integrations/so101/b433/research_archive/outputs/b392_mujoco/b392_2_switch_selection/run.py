import json
from pathlib import Path

ROOT = Path("outputs/b392_mujoco")

SOURCE = ROOT / (
    "b392_1_act_safety_scan/"
    "B392_1_RESULTS.json"
)

OUT = ROOT / "b392_2_switch_selection"
OUT.mkdir(parents=True, exist_ok=True)

data = json.loads(SOURCE.read_text())
rows = data["rows"]

assert len(rows) == 359

def first_bad(predicate):
    for r in rows:
        if predicate(r):
            return r["frame"]
    return None

first_strict_fail = first_bad(
    lambda r: not r["strict_pass"]
)

first_environment_fail = first_bad(
    lambda r: r["environment_worst_mm"] < -0.05
)

first_nonpad_fail = first_bad(
    lambda r: r["object_nonpad_worst_mm"] < -0.05
)

first_tip_fail = first_bad(
    lambda r: r["min_tip_gap_mm"] < 3.0
)

first_object_contact = first_bad(
    lambda r: (
        r["object_tip_contacts"] > 0
        or r["object_nonpad_contacts"] > 0
    )
)

print("=" * 76)
print("B392.2 FIRST COLLISION AND SWITCH POINT SELECTION")
print("=" * 76)

print("FIRST_STRICT_FAIL:", first_strict_fail)
print("FIRST_ENVIRONMENT_FAIL:", first_environment_fail)
print("FIRST_NONPAD_FAIL:", first_nonpad_fail)
print("FIRST_TIP_GAP_FAIL:", first_tip_fail)
print("FIRST_OBJECT_CONTACT:", first_object_contact)

# Only search before the first failure.
# Do not mistake later retreat frames for pregrasp states.

search_end = (
    first_strict_fail - 1
    if first_strict_fail is not None
    else len(rows)
)

candidates = []

for r in rows:

    frame = r["frame"]

    if frame > search_end:
        break

    if not r["strict_pass"]:
        continue

    # Require 10 consecutive passing frames,
    # including the current frame.
    if frame < 10:
        continue

    history = rows[frame - 10:frame]

    if not all(
        x["strict_pass"]
        for x in history
    ):
        continue

    # Prefer being close enough to the object
    # while preserving at least 3 mm clearance.
    gap = r["min_tip_gap_mm"]

    if not (3.0 <= gap <= 80.0):
        continue

    # Rank by distance to the object first.
    # Frame recency breaks ties.
    score = gap

    candidates.append({
        "frame": frame,
        "score": score,
        "min_tip_gap_mm": gap,
        "fixed_min_gap_mm":
            r["fixed_min_gap_mm"],
        "moving_min_gap_mm":
            r["moving_min_gap_mm"],
        "environment_worst_mm":
            r["environment_worst_mm"],
        "internal_worst_mm":
            r["internal_worst_mm"],
        "object_nonpad_worst_mm":
            r["object_nonpad_worst_mm"],
        "q_deg": r["q_deg"]
    })

candidates.sort(
    key=lambda x: (
        x["score"],
        -x["frame"]
    )
)

print("\n========== FIRST FAILURE NEIGHBORHOOD ==========")

if first_strict_fail is not None:

    start = max(1, first_strict_fail - 20)
    end = min(len(rows), first_strict_fail + 5)

    for frame in range(start, end + 1):

        r = rows[frame - 1]

        print(
            f"FRAME={frame:3d} "
            f"PASS={str(r['strict_pass']):5s} "
            f"ENV={r['environment_worst_mm']:8.3f} "
            f"INTERNAL={r['internal_worst_mm']:8.3f} "
            f"NONPAD={r['object_nonpad_worst_mm']:8.3f} "
            f"TIP_GAP={r['min_tip_gap_mm']:8.3f} "
            f"TIP_CONTACTS={r['object_tip_contacts']}"
        )

print("\n========== TOP SWITCH CANDIDATES ==========")

for rank, c in enumerate(candidates[:10], start=1):

    print(
        f"RANK={rank:2d} "
        f"FRAME={c['frame']:3d} "
        f"TIP_GAP={c['min_tip_gap_mm']:8.3f}mm "
        f"ENV={c['environment_worst_mm']:8.3f}mm"
    )

result = {
    "stage": "B392.2",
    "first_strict_fail": first_strict_fail,
    "first_environment_fail": first_environment_fail,
    "first_nonpad_fail": first_nonpad_fail,
    "first_tip_gap_fail": first_tip_fail,
    "first_object_contact": first_object_contact,
    "search_end": search_end,
    "candidate_count": len(candidates),
    "top_candidates": candidates[:20],
    "selected_candidate": (
        candidates[0] if candidates else None
    ),
    "selection_is_provisional": True,
    "trajectory_continuity_verified": False,
    "full_grasp_path_verified": False,
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0
}

output = OUT / "B392_2_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("SEARCH_END:", search_end)
print("CANDIDATE_COUNT:", len(candidates))

if candidates:
    print(
        "BEST_CANDIDATE_FRAME:",
        candidates[0]["frame"]
    )
    print(
        "BEST_CANDIDATE_GAP_MM:",
        candidates[0]["min_tip_gap_mm"]
    )
else:
    print("BEST_CANDIDATE_FRAME: NONE")

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("READ_ONLY_SOURCE=YES")
print("MUJOCO_SIMULATION=NO")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.2 COMPLETE")
