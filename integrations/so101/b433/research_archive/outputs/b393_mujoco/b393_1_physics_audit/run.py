import os
import json
from pathlib import Path

import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

scene = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

out = Path(
    "outputs/b393_mujoco/b393_1_physics_audit"
)

out.mkdir(parents=True, exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(scene))

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"GEOM_{i}"
    )

def body_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, i
        ) or f"BODY_{i}"
    )

records = []

print("=" * 72)
print("B393.1 PHYSICS MODEL AUDIT")
print("=" * 72)

print("TIMESTEP:", m.opt.timestep)
print("GRAVITY:", m.opt.gravity.tolist())

for i in range(m.ngeom):

    gn = geom_name(i)
    bid = int(m.geom_bodyid[i])
    bn = body_name(bid)

    relevant = (
        "jaw" in gn.lower()
        or "jaw" in bn.lower()
        or "object" in gn.lower()
        or "table" in gn.lower()
        or i == 53
    )

    if not relevant:
        continue

    item = {
        "geom_id": i,
        "geom": gn,
        "body": bn,
        "type": int(m.geom_type[i]),
        "contype": int(m.geom_contype[i]),
        "conaffinity": int(m.geom_conaffinity[i]),
        "friction": m.geom_friction[i].tolist(),
        "solref": m.geom_solref[i].tolist(),
        "solimp": m.geom_solimp[i].tolist(),
        "body_mass_kg": float(m.body_mass[bid])
    }

    records.append(item)

    print(
        f"\nGEOM={gn}",
        f"ID={i}",
        f"BODY={bn}"
    )

    print(
        "TYPE=", item["type"],
        "CONTYPE=", item["contype"],
        "CONAFFINITY=", item["conaffinity"]
    )

    print("FRICTION=", item["friction"])
    print("BODY_MASS_KG=", item["body_mass_kg"])
    print("SOLREF=", item["solref"])
    print("SOLIMP=", item["solimp"])

report = {
    "stage": "B393.1",
    "scene": str(scene),
    "timestep": float(m.opt.timestep),
    "gravity": m.opt.gravity.tolist(),
    "geometries": records,
    "model_audit_only": True,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

path = out / "B393_1_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print("\n========== SUMMARY ==========")
print("AUDITED_GEOMS:", len(records))
print("TIMESTEP:", m.opt.timestep)
print("MODEL_AUDIT_ONLY: True")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B393.1 COMPLETE")
