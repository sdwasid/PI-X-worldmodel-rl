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
    "b396_62_actuator_mapping"
)

assert SCENE.is_file(), SCENE

model = mujoco.MjModel.from_xml_path(str(SCENE))

assert model.nu == 6
assert model.njnt >= 6

aid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper",
)

jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper",
)

assert aid >= 0
assert jid >= 0
assert int(model.actuator_trnid[aid, 0]) == jid

print("========== B396.62.3 GRIPPER GEOMETRY ==========")

print("SCENE:", SCENE)
print("ACTUATOR_ID:", aid)
print("JOINT_ID:", jid)

print()
print("========== GRIPPER JOINT ==========")

joint_body = int(model.jnt_bodyid[jid])

joint_body_name = mujoco.mj_id2name(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    joint_body,
)

print("JOINT_BODY:", joint_body_name)
print("JOINT_AXIS:", model.jnt_axis[jid].tolist())
print("JOINT_POS:", model.jnt_pos[jid].tolist())
print("JOINT_RANGE:", model.jnt_range[jid].tolist())

print()
print("========== GRIPPER ACTUATOR ==========")

print(
    "TRANSMISSION_TYPE:",
    int(model.actuator_trntype[aid]),
)

print(
    "GAIN_TYPE:",
    int(model.actuator_gaintype[aid]),
)

print(
    "BIAS_TYPE:",
    int(model.actuator_biastype[aid]),
)

print(
    "GAIN_PARAMETERS:",
    model.actuator_gainprm[aid].tolist(),
)

print(
    "BIAS_PARAMETERS:",
    model.actuator_biasprm[aid].tolist(),
)

print(
    "GEAR:",
    model.actuator_gear[aid].tolist(),
)

print(
    "CTRL_LIMITED:",
    bool(model.actuator_ctrllimited[aid]),
)

print(
    "CTRL_RANGE:",
    model.actuator_ctrlrange[aid].tolist(),
)

print(
    "FORCE_LIMITED:",
    bool(model.actuator_forcelimited[aid]),
)

print(
    "FORCE_RANGE:",
    model.actuator_forcerange[aid].tolist(),
)

print()
print("========== CONTACT GEOMETRIES ==========")

geoms = []

for gid in range(model.ngeom):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        gid,
    ) or f"geom_{gid}"

    bid = int(model.geom_bodyid[gid])

    body = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        bid,
    )

    lname = name.lower()
    lbody = (body or "").lower()

    if not any(
        key in lname or key in lbody
        for key in [
            "gripper",
            "jaw",
            "finger",
            "pad",
        ]
    ):
        continue

    entry = {
        "geom_id": gid,
        "geom_name": name,
        "body_name": body,
        "geom_type": int(model.geom_type[gid]),
        "geom_size": model.geom_size[gid].tolist(),
        "geom_pos": model.geom_pos[gid].tolist(),
        "friction": model.geom_friction[gid].tolist(),
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(model.geom_conaffinity[gid]),
    }

    geoms.append(entry)

    print()
    print("GEOM:", name)
    print("BODY:", body)
    print("TYPE:", entry["geom_type"])
    print("SIZE:", entry["geom_size"])
    print("POS:", entry["geom_pos"])
    print("FRICTION:", entry["friction"])
    print("CONTYPE:", entry["contype"])
    print("CONAFFINITY:", entry["conaffinity"])

print()
print("========== MODEL COUNTS ==========")

print("NGEOM:", model.ngeom)
print("NBODY:", model.nbody)
print("MATCHED_GRIPPER_GEOMS:", len(geoms))

result = {
    "experiment": "B396.62.3",
    "scene": str(SCENE),
    "gripper_joint": {
        "joint_id": jid,
        "body": joint_body_name,
        "axis": model.jnt_axis[jid].tolist(),
        "position": model.jnt_pos[jid].tolist(),
        "range": model.jnt_range[jid].tolist(),
    },
    "gripper_actuator": {
        "actuator_id": aid,
        "transmission_type": int(model.actuator_trntype[aid]),
        "gain_type": int(model.actuator_gaintype[aid]),
        "bias_type": int(model.actuator_biastype[aid]),
        "gain_parameters": model.actuator_gainprm[aid].tolist(),
        "bias_parameters": model.actuator_biasprm[aid].tolist(),
        "gear": model.actuator_gear[aid].tolist(),
        "ctrl_range": model.actuator_ctrlrange[aid].tolist(),
        "force_limited": bool(model.actuator_forcelimited[aid]),
        "force_range": model.actuator_forcerange[aid].tolist(),
    },
    "gripper_geometries": geoms,
    "active_scale": 0.0,
    "simulation_started": False,
    "training_started": False,
    "hardware_deployment_allowed": False,
}

OUT.mkdir(parents=True, exist_ok=True)

dst = OUT / "B396_62_3_GEOMETRY.json"

dst.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.62.3 SUMMARY ==========")
print("GRIPPER_ACTUATOR_FOUND:", aid >= 0)
print("GRIPPER_JOINT_FOUND:", jid >= 0)
print("MATCHED_GRIPPER_GEOMS:", len(geoms))
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", dst)
print("B396.62.3 GEOMETRY AUDIT COMPLETE")
