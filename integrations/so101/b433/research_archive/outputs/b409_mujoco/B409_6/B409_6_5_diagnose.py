import json
from pathlib import Path
import numpy as np

ROOT = Path(
    "outputs/b409_mujoco/B409_6/B409_6_4"
)

EPISODES = [0, 18, 37, 56, 74]

print("========== B409.6.5 ROOT CAUSE DIAGNOSTIC ==========")

for ep in EPISODES:
    path = ROOT / f"EP{ep:02d}" / f"B409_6_4_EP{ep:02d}.json"

    assert path.is_file(), f"MISSING: {path}"

    data = json.loads(path.read_text())
    records = data.get("records", [])

    print(f"\n========== EP{ep:02d} ==========")
    print("RECORDS:", len(records))
    print("TOP LEVEL KEYS:", list(data.keys()))

    if not records:
        print("NO_RECORDS")
        continue

    print("RECORD KEYS:", list(records[0].keys()))

    latch = [
        (i, r) for i, r in enumerate(records)
        if r.get("gripper_latched") is True
    ]

    both = [
        (i, r) for i, r in enumerate(records)
        if r.get("fixed_pad_contact")
        and r.get("moving_pad_contact")
    ]

    print("LATCH_FRAMES:", len(latch))
    print("BOTH_PAD_FRAMES:", len(both))

    if latch:
        for i, r in [latch[0], latch[-1]]:
            print(
                "LATCH EVENT:",
                "INDEX", i,
                "STEP", r.get("step"),
                "OBJECT", r.get("object_xyz"),
                "GAP", r.get("jaw_gap_mm"),
            )

    if both:
        print(
            "FIRST BOTH CONTACT:",
            both[0][0],
            "STEP:",
            both[0][1].get("step"),
        )

    # Discover slip-related fields without assuming their names.
    slip_keys = [
        k for k in records[0]
        if "slip" in k.lower()
    ]

    print("SLIP FIELDS:", slip_keys)

    for key in slip_keys:
        values = []
        for i, r in enumerate(records):
            value = r.get(key)
            if isinstance(value, (int, float)):
                values.append((abs(value), i, value))

        if values:
            maximum = max(values)
            print(
                "MAX SLIP:",
                key,
                "INDEX:", maximum[1],
                "VALUE:", maximum[2],
            )

    # Print object and gripper-related data around first latch.
    if latch:
        center = latch[0][0]
        print("LATCH NEIGHBORHOOD:")

        for i in range(max(0, center-3), min(len(records), center+6)):
            r = records[i]

            relevant = {
                k: v for k, v in r.items()
                if any(
                    token in k.lower()
                    for token in [
                        "step", "object_xyz", "gripper",
                        "contact", "slip", "latch",
                        "jaw_gap", "force"
                    ]
                )
            }

            print(i, json.dumps(
                relevant, ensure_ascii=False
            ))

print("\n========== B409.6.5 DIAGNOSTIC COMPLETE ==========")
print("READ_ONLY: YES")
print("XML_MODIFIED: NO")
print("PHYSICS_STEP: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
