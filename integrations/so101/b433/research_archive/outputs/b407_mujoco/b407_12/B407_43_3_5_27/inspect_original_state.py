import json
from pathlib import Path

ROOT = Path("outputs/b386_mujoco/b386_9_84")

FILES = [
    ROOT / "b386_72/b386_72_5_dynamic_replay.json",
    ROOT / "b386_72/b386_72_5_diagnostic_replay.json",
    ROOT / "b386_72/b386_72_7_7_matched_timing.json",
    ROOT / "b386_72/b386_72_7_7_offset_dynamic.json",
    ROOT / "joint_tracking_report.json",
]

KEYWORDS = (
    "frame", "step", "time", "timestamp",
    "object", "quat", "orient", "rotation",
    "position", "velocity", "qpos", "qvel",
    "joint", "actual", "target"
)

def inspect(obj, path="$", depth=0):
    if depth > 12:
        return

    if isinstance(obj, dict):
        keys = list(obj.keys())

        if any(k in obj for k in ("frame", "step", "timestamp")):
            frame = obj.get("frame", obj.get("step", "?"))

            if str(frame).isdigit() and 100 <= int(frame) <= 135:
                print("\nRECORD:", path)
                print("FRAME:", frame)

                for k, v in obj.items():
                    if any(w in k.lower() for w in KEYWORDS):
                        if isinstance(v, (list, dict)):
                            print(k, "TYPE:", type(v).__name__,
                                  "VALUE:", str(v)[:350])
                        else:
                            print(k, "=", v)

        if depth == 0:
            print("ROOT KEYS:", keys[:100])

        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                inspect(v, f"{path}.{k}", depth + 1)

    elif isinstance(obj, list):
        if obj:
            inspect(obj[0], f"{path}[0]", depth + 1)

            for i, item in enumerate(obj[1:], 1):
                if isinstance(item, (dict, list)):
                    inspect(item, f"{path}[{i}]", depth + 1)

for file in FILES:
    print("\n" + "=" * 75)
    print("FILE:", file)

    if not file.exists():
        print("MISSING")
        continue

    print("SIZE:", file.stat().st_size)

    try:
        with file.open() as f:
            data = json.load(f)

        inspect(data)

    except Exception as e:
        print("ERROR:", repr(e))

print("\n========== INSPECTION COMPLETE ==========")
print("PHYSICS_STEP=FALSE")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("ACTIVE_SCALE=0.0")
