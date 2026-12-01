import json
import math
from pathlib import Path

BASE = Path("outputs/b409_mujoco/B409_6")
OUT = BASE / "B409_6_16"
OUT.mkdir(parents=True, exist_ok=True)

results = {}

def fmt(v, digits=3):
    if isinstance(v, (int, float)) and math.isfinite(v):
        return round(v, digits)
    return v

for label, offset in [("YM4", -4), ("YM2", -2)]:
    path = (
        BASE / "B409_6_15" / label / "EP56"
        / "B409_6_15_EP56.json"
    )

    assert path.is_file(), f"MISSING: {path}"

    data = json.loads(path.read_text())
    rows = data["records"]

    print("\n" + "=" * 75)
    print(f"EP56 OFFSET_Y={offset}mm")
    print("=" * 75)

    latch = data.get("gripper_latch_step")

    lift_rows = [
        r for r in rows
        if r.get("b611_phase") == "LIFT"
    ]

    abort_rows = [
        r for r in rows
        if r.get("b611_phase") == "ABORT"
    ]

    first_lift = (
        lift_rows[0]["step"] if lift_rows else None
    )

    first_abort = (
        abort_rows[0]["step"] if abort_rows else None
    )

    print("LATCH_STEP:", latch)
    print("FIRST_LIFT_STEP:", first_lift)
    print("FIRST_ABORT_STEP:", first_abort)
    print("ABORT_REASON:", data.get("b611_abort_reason"))

    if first_lift is None:
        print("NO_LIFT_ROWS")
        continue

    start = max(1, first_lift - 5)
    end = min(len(rows), (first_abort or first_lift + 20) + 5)

    selected = [
        r for r in rows
        if start <= r["step"] <= end
    ]

    print("\n========== FRAME-BY-FRAME ==========")
    print(
        "STEP PHASE BOTH GAP_mm "
        "FIX_N MOV_N SLIP_mm OBJ_Z_mm "
        "J2_ERR_deg J2_FORCE_RATIO LIFT_CMD_mm"
    )

    timeline = []

    for r in selected:
        both = bool(
            r.get("fixed_pad_contact")
            and r.get("moving_pad_contact")
        )

        errors = r.get("tracking_error_deg") or []
        ratios = r.get("actuator_force_limit_ratio") or []

        j2_error = errors[1] if len(errors) > 1 else None
        j2_ratio = ratios[1] if len(ratios) > 1 else None

        xyz = r.get("object_xyz") or []
        object_z = xyz[2] * 1000 if len(xyz) > 2 else None

        record = {
            "step": r["step"],
            "phase": r.get("b611_phase"),
            "both": both,
            "jaw_gap_mm": r.get("jaw_gap_mm"),
            "fixed_force_N": r.get("fixed_pad_force_N"),
            "moving_force_N": r.get("moving_pad_force_N"),
            "slip_mm": r.get("relative_slip_mm"),
            "object_z_mm": object_z,
            "joint2_error_deg": j2_error,
            "joint2_force_limit_ratio": j2_ratio,
            "lift_command_mm": r.get("b611_lift_progress_mm"),
        }

        timeline.append(record)

        print(
            record["step"],
            record["phase"],
            int(both),
            fmt(record["jaw_gap_mm"]),
            fmt(record["fixed_force_N"]),
            fmt(record["moving_force_N"]),
            fmt(record["slip_mm"]),
            fmt(record["object_z_mm"]),
            fmt(j2_error),
            fmt(j2_ratio),
            fmt(record["lift_command_mm"]),
        )

    print("\n========== CONTACT LOSS DETAILS ==========")

    for r in selected:
        if r["step"] < first_lift:
            continue

        if (
            not r.get("fixed_pad_contact")
            or not r.get("moving_pad_contact")
        ):
            print(
                "STEP:", r["step"],
                "PHASE:", r.get("b611_phase"),
                "FIXED:", r.get("fixed_pad_contact"),
                "MOVING:", r.get("moving_pad_contact"),
                "FIX_N:", fmt(r.get("fixed_pad_force_N")),
                "MOV_N:", fmt(r.get("moving_pad_force_N")),
            )

            pairs = r.get("all_contact_pairs") or []
            object_pairs = [
                p for p in pairs
                if "b386_object_geom" in (
                    str(p.get("geom1", ""))
                    + str(p.get("geom2", ""))
                )
            ]

            print(
                "OBJECT_CONTACT_PAIRS:",
                json.dumps(
                    object_pairs[:12],
                    ensure_ascii=False
                )
            )

            if r["step"] >= (first_abort or 10**9):
                break

    results[str(offset)] = {
        "latch_step": latch,
        "first_lift_step": first_lift,
        "first_abort_step": first_abort,
        "abort_reason": data.get("b611_abort_reason"),
        "timeline": timeline,
    }

report = OUT / "B409_6_16_DIAGNOSIS.json"

report.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.16 COMPLETE ==========")
print("CASES:", len(results))
print("READ_ONLY_SOURCE: YES")
print("SIMULATION_RUN: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", report)
