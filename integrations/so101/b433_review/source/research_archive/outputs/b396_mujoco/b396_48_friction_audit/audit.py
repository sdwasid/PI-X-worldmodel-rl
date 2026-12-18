import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_48_friction_audit/"
    "B396_48_RESULTS.json"
)

assert SCENE.is_file()

model = mujoco.MjModel.from_xml_path(str(SCENE))

print("========== B396.48 FRICTION AUDIT ==========")

print("MODEL_TIMESTEP_S:", model.opt.timestep)
print("MODEL_NGEOM:", model.ngeom)
print("MODEL_NBODY:", model.nbody)

print()
print("========== OBJECT AND JAW GEOMETRIES ==========")

geometries = []

for gid in range(model.ngeom):

    name = (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid,
        ) or ""
    )

    if not (
        "jaw" in name.lower()
        or "object" in name.lower()
    ):
        continue

    friction = np.asarray(
        model.geom_friction[gid],
        dtype=float,
    )

    body_id = int(model.geom_bodyid[gid])

    body_name = (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
        ) or ""
    )

    item = {
        "geom_id": gid,
        "name": name,
        "body": body_name,
        "friction": friction.tolist(),
        "condim": int(model.geom_condim[gid]),
        "solref": np.asarray(
            model.geom_solref[gid]
        ).tolist(),
        "solimp": np.asarray(
            model.geom_solimp[gid]
        ).tolist(),
    }

    geometries.append(item)

    print(
        f"GEOM={name} "
        f"BODY={body_name} "
        f"FRICTION={friction.tolist()} "
        f"CONDIM={item['condim']}"
    )

print()
print("========== CONTACT API ==========")

for name in [
    "mj_contactForce",
    "mj_jacGeom",
    "mj_objectVelocity",
]:
    print(
        f"{name}:",
        hasattr(mujoco, name),
    )

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.48",
            "scene": str(SCENE),
            "timestep_s": float(model.opt.timestep),
            "geometries": geometries,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.48 SUMMARY ==========")
print("GEOMETRIES_FOUND:", len(geometries))
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.48 FRICTION AUDIT COMPLETE")
