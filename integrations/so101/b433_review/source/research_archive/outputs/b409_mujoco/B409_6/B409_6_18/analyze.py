import json
from pathlib import Path

ROOT = Path("outputs/b409_mujoco/B409_6")
OUT = ROOT / "B409_6_18"
OUT.mkdir(parents=True, exist_ok=True)

results = []

for label, offset in [("YM4", -4), ("YM2", -2)]:

    path = (
        ROOT / "B409_6_15" / label / "EP56"
        / "B409_6_15_EP56.json"
    )

    data = json.loads(path.read_text())
    records = data["records"]

    lift = next(
        r["step"] for r in records
        if r.get("b611_phase") == "LIFT"
    )

    abort = next(
        r["step"] for r in records
        if r.get("b611_phase") == "ABORT"
    )

    print()
    print("=" * 75)
    print("EP56 Y_OFFSET:", offset, "mm")
    print("LIFT:", lift, "ABORT:", abort)
    print("=" * 75)

    selected = [
        r for r in records
        if lift - 3 <= r["step"] <= abort + 1
    ]

    summary = []

    for r in selected:

        pairs = [
            p for p in r.get("all_contact_pairs", [])
            if "b386_object_geom" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        table = [
            p for p in pairs
            if "table" in (
                str(p.get("geom1", "")).lower()
                + str(p.get("geom2", "")).lower()
            )
        ]

        fixed = [
            p for p in pairs
            if "fixed_jaw" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        moving = [
            p for p in pairs
            if "moving_jaw" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        item = {
            "step": r["step"],
            "phase": r.get("b611_phase"),
            "object_xyz": r.get("object_xyz"),
            "jaw_gap_mm": r.get("jaw_gap_mm"),
            "fixed_contact": r.get("fixed_pad_contact"),
            "moving_contact": r.get("moving_pad_contact"),
            "fixed_force_N": r.get("fixed_pad_force_N"),
            "moving_force_N": r.get("moving_pad_force_N"),
            "slip_mm": r.get("relative_slip_mm"),
            "table_contacts": table,
            "fixed_contacts": fixed,
            "moving_contacts": moving,
        }

        summary.append(item)

        print()
        print("STEP:", item["step"], "PHASE:", item["phase"])
        print("OBJECT_XYZ:", item["object_xyz"])
        print("JAW_GAP_MM:", item["jaw_gap_mm"])
        print(
            "PAD_FORCES_N:",
            item["fixed_force_N"],
            item["moving_force_N"],
        )
        print("SLIP_MM:", item["slip_mm"])
        print("TABLE:", json.dumps(table, ensure_ascii=False))
        print("FIXED:", json.dumps(fixed, ensure_ascii=False))
        print("MOVING:", json.dumps(moving, ensure_ascii=False))

    results.append({
        "episode": 56,
        "offset_y_mm": offset,
        "first_lift_step": lift,
        "first_abort_step": abort,
        "timeline": summary,
    })

output = OUT / "B409_6_18_CONTACT_ANALYSIS.json"

output.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)

print()
print("========== B409.6.18 FINAL ==========")
print("CASES:", len(results))
print("SIMULATION_RERUN: NO")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", output)
