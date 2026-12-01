import os
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

DATA = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_1/"
    "B407_1_REPORT.json"
)

assert SCENE.is_file(), f"SCENE_NOT_FOUND: {SCENE}"
assert DATA.is_file(), f"DATA_NOT_FOUND: {DATA}"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

with np.load(DATA, allow_pickle=False) as f:
    states = np.asarray(f["states"], dtype=np.float64)

assert states.shape == (20, 6)
assert np.isfinite(states).all()

print("========== B407.1 MODEL ==========")
print("NQ:", model.nq)
print("NV:", model.nv)
print("NU:", model.nu)
print("NJOINT:", model.njnt)
print("NGEOM:", model.ngeom)

print()
print("========== JOINT MAPPING ==========")

joints = []

for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        i,
    )

    item = {
        "id": i,
        "name": name,
        "qposadr": int(model.jnt_qposadr[i]),
        "type": int(model.jnt_type[i]),
        "range": model.jnt_range[i].tolist(),
    }

    joints.append(item)

    print(item)

print()
print("========== ACTUATOR MAPPING ==========")

actuators = []

for i in range(model.nu):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i,
    )

    item = {
        "id": i,
        "name": name,
        "joint_id": int(model.actuator_trnid[i, 0]),
        "ctrlrange": model.actuator_ctrlrange[i].tolist(),
    }

    actuators.append(item)

    print(item)

print()
print("========== GEOMETRY INVENTORY ==========")

geometries = []

for i in range(model.ngeom):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        i,
    )

    body_id = int(model.geom_bodyid[i])

    body_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id,
    )

    item = {
        "id": i,
        "name": name,
        "body": body_name,
        "body_id": body_id,
        "type": int(model.geom_type[i]),
        "size": model.geom_size[i].tolist(),
        "contype": int(model.geom_contype[i]),
        "conaffinity": int(model.geom_conaffinity[i]),
    }

    geometries.append(item)

    print(
        "GEOM:",
        i,
        "NAME:", name,
        "BODY:", body_name,
        "TYPE:", item["type"],
        "SIZE:", item["size"],
    )

print()
print("========== INITIALIZATION COLLISIONS ==========")

sample_results = []
pair_summary = {}

for sample_id, state in enumerate(states):

    mujoco.mj_resetData(model, data)

    # 仅用于诊断的暂定映射：
    # 数据集前5维按角度转弧度。
    # 不将其视为已验证的真实坐标映射。
    data.qpos[:5] = np.deg2rad(state[:5])

    # 保留XML中的夹爪和物体默认状态。
    mujoco.mj_forward(model, data)

    contacts = []
    severe = 0
    max_pen = 0.0

    for k in range(data.ncon):

        c = data.contact[k]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        penetration_mm = max(
            0.0,
            -float(c.dist) * 1000.0,
        )

        if penetration_mm > 1.0:
            severe += 1

        max_pen = max(
            max_pen,
            penetration_mm,
        )

        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])

        name1 = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            b1,
        ) or f"body_{b1}"

        name2 = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            b2,
        ) or f"body_{b2}"

        pair = " <-> ".join(
            sorted([name1, name2])
        )

        if pair not in pair_summary:
            pair_summary[pair] = {
                "contacts": 0,
                "over_1mm": 0,
                "max_pen_mm": 0.0,
                "samples": set(),
            }

        entry = pair_summary[pair]

        entry["contacts"] += 1
        entry["over_1mm"] += int(
            penetration_mm > 1.0
        )
        entry["max_pen_mm"] = max(
            entry["max_pen_mm"],
            penetration_mm,
        )
        entry["samples"].add(sample_id)

        contacts.append({
            "geom1": g1,
            "geom2": g2,
            "body1": name1,
            "body2": name2,
            "penetration_mm": penetration_mm,
        })

    sample_results.append({
        "sample": sample_id,
        "contact_count": len(contacts),
        "over_1mm": severe,
        "max_pen_mm": max_pen,
        "contacts": contacts,
    })

    print(
        f"SAMPLE={sample_id:02d}",
        f"CONTACTS={len(contacts)}",
        f"OVER_1MM={severe}",
        f"MAX_PEN_MM={max_pen:.3f}",
    )

print()
print("========== COLLISION PAIR RANKING ==========")

ranking = sorted(
    pair_summary.items(),
    key=lambda x: (
        x[1]["over_1mm"],
        x[1]["max_pen_mm"],
    ),
    reverse=True,
)

for pair, item in ranking:

    print(
        f"PAIR={pair}",
        f"CONTACTS={item['contacts']}",
        f"OVER_1MM={item['over_1mm']}",
        f"MAX_PEN_MM={item['max_pen_mm']:.3f}",
        f"SAMPLES={len(item['samples'])}",
    )

for item in pair_summary.values():
    item["samples"] = sorted(item["samples"])

total_severe = sum(
    x["over_1mm"]
    for x in sample_results
)

report = {
    "stage": "B407.1",
    "scene": str(SCENE),
    "samples": len(sample_results),
    "model": {
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "njnt": model.njnt,
        "ngeom": model.ngeom,
    },
    "joints": joints,
    "actuators": actuators,
    "geometries": geometries,
    "sample_results": sample_results,
    "pair_summary": pair_summary,
    "total_over_1mm": total_severe,
    "coordinate_mapping_verified": False,
    "object_pose_aligned": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

OUT.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B407.1 FINAL ==========")
print("SAMPLES:", len(sample_results))
print("TOTAL_OVER_1MM:", total_severe)
print("COORDINATE_MAPPING_VERIFIED: False")
print("OBJECT_POSE_ALIGNED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", OUT)
