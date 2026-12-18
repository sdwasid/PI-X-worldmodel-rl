import json
import math
from pathlib import Path

ROOT = Path("outputs")
OUT = ROOT / "b389_mujoco/b390_4_contact_kinematics"
OUT.mkdir(parents=True, exist_ok=True)

target_lift = 98.476
target_force = 38.482

candidates = []

# 不再限定报告目录和固定指标。
for p in ROOT.rglob("*.json"):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            continue

        records = d.get("records")
        if not isinstance(records, list) or len(records) != 359:
            continue

        lift = float(d.get("object_lift_mm", -999))
        force = float(d.get("max_normal_force_N", -999))

        score = abs(lift-target_lift) + 0.2*abs(force-target_force)

        candidates.append((score, p, d))

    except Exception:
        continue

assert candidates, "NO_359_FRAME_REPORT_FOUND"

# 优先选择 B390.3 报告。
b390 = [
    x for x in candidates
    if "b390_3" in str(x[1]).lower()
    or "390_3" in str(x[1]).lower()
]

pool = b390 if b390 else candidates
score, source, report = min(pool, key=lambda x: x[0])

records = report["records"]
keys = list(records[0])

def locate(*patterns):
    for k in keys:
        if all(x in k.lower() for x in patterns):
            return k
    return None

xyz_key = locate("object", "xyz")
quat_key = locate("object", "quaternion")

assert xyz_key, f"OBJECT_POSITION_NOT_FOUND: {keys}"

fixed_key = locate("fixed", "material", "slip")
moving_key = locate("moving", "material", "slip")

def distance(a, b):
    return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))

def rotation(q0, q):
    dot = abs(sum(a*b for a,b in zip(q0,q)))
    dot = min(1.0,max(-1.0,dot))
    return math.degrees(2*math.acos(dot))

xyz0 = records[0][xyz_key]
quat0 = records[0].get(quat_key) if quat_key else None

path = 0.0
previous = xyz0
displacements = []
rotations = []
fixed_slips = []
moving_slips = []

for r in records:
    xyz = r[xyz_key]

    path += distance(previous, xyz)*1000
    previous = xyz

    displacements.append(distance(xyz0,xyz)*1000)

    if quat0 is not None:
        rotations.append(rotation(quat0,r[quat_key]))

    if fixed_key:
        fixed_slips.append(float(r[fixed_key] or 0))

    if moving_key:
        moving_slips.append(float(r[moving_key] or 0))

result = {
    "stage": "B390.4.1",
    "source": str(source),
    "source_score": score,
    "frames": len(records),
    "object_path_length_mm": path,
    "max_object_displacement_mm": max(displacements),
    "max_object_rotation_deg": max(rotations) if rotations else None,
    "max_fixed_pad_slip_mm": max(fixed_slips) if fixed_slips else None,
    "max_moving_pad_slip_mm": max(moving_slips) if moving_slips else None,
    "active_scale": 0.0,
}

dst = OUT / "B390_4_1_kinematics.json"
dst.write_text(json.dumps(result,indent=2,ensure_ascii=False))

print("\n========== B390.4.1 RESULTS ==========")
print("SOURCE:",source)
print("FRAMES:",len(records))
print("OBJECT PATH MM:",round(path,3))
print("MAX DISPLACEMENT MM:",round(max(displacements),3))
print("MAX ROTATION DEG:",result["max_object_rotation_deg"])
print("FIXED PAD SLIP:",result["max_fixed_pad_slip_mm"])
print("MOVING PAD SLIP:",result["max_moving_pad_slip_mm"])
print("ACTIVE_SCALE:",result["active_scale"])
print("REPORT:",dst)
print("B390_4_1_COMPLETE")
