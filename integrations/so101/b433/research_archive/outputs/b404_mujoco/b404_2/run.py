import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b404_mujoco/b404_2"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

STATES = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

with np.load(STATES, allow_pickle=False) as f:
    states = np.asarray(f["states"], dtype=np.float64)

assert states.shape == (20, 6)
assert np.isfinite(states).all()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert model.nq == 13

free_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert free_id >= 0

free_adr = int(model.jnt_qposadr[free_id])
assert free_adr == 6

object_body_id = int(model.jnt_bodyid[free_id])

# 只在本次诊断使用的内存模型中禁用物体碰撞。
# 不修改原始XML，不影响机械臂、桌面、收纳盒及相机碰撞。
object_geom_ids = [
    gid
    for gid in range(model.ngeom)
    if int(model.geom_bodyid[gid]) == object_body_id
]

assert object_geom_ids, "OBJECT_GEOMS_NOT_FOUND"

print("========== B404.2 OBJECT ISOLATION ==========")
print("OBJECT_BODY_ID:", object_body_id)
print("OBJECT_GEOM_IDS:", object_geom_ids)

results = {}

for mode in ("BASELINE", "OBJECT_COLLISION_DISABLED"):

    # 每组重新加载模型，避免上一组配置污染。
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)

    if mode == "OBJECT_COLLISION_DISABLED":

        for gid in object_geom_ids:
            m.geom_contype[gid] = 0
            m.geom_conaffinity[gid] = 0

    records = []

    for i in range(20):

        mujoco.mj_resetData(m, d)

        d.qpos[:5] = np.deg2rad(states[i, :5])

        # 保持模型默认夹爪和物体状态。
        mujoco.mj_forward(m, d)

        contacts = []

        for k in range(d.ncon):

            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            penetration_mm = max(
                0.0,
                -float(c.dist) * 1000.0,
            )

            contacts.append({
                "geom1_id": g1,
                "geom2_id": g2,
                "penetration_mm": penetration_mm,
            })

        records.append({
            "sample": i,
            "contacts": len(contacts),
            "over_1mm": sum(
                x["penetration_mm"] > 1.0
                for x in contacts
            ),
            "max_penetration_mm": max(
                (
                    x["penetration_mm"]
                    for x in contacts
                ),
                default=0.0,
            ),
        })

    results[mode] = {
        "total_contacts": sum(
            r["contacts"] for r in records
        ),
        "over_1mm": sum(
            r["over_1mm"] for r in records
        ),
        "max_penetration_mm": max(
            r["max_penetration_mm"]
            for r in records
        ),
        "records": records,
    }

    print()
    print("MODE:", mode)
    print(
        "TOTAL_CONTACTS:",
        results[mode]["total_contacts"],
    )
    print(
        "OVER_1MM:",
        results[mode]["over_1mm"],
    )
    print(
        "MAX_PEN_MM:",
        round(
            results[mode]["max_penetration_mm"],
            4,
        ),
    )

baseline = results["BASELINE"]
isolated = results["OBJECT_COLLISION_DISABLED"]

report = {
    "stage": "B404.2",
    "purpose": "diagnostic object collision isolation",
    "results": results,
    "contact_reduction": (
        baseline["total_contacts"]
        - isolated["total_contacts"]
    ),
    "over_1mm_reduction": (
        baseline["over_1mm"]
        - isolated["over_1mm"]
    ),
    "object_collision_disabled_for_diagnostic_only": True,
    "original_xml_modified": False,
    "full_scene_state_recovered": False,
    "coordinate_alignment_verified": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

path = OUT / "B404_2_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B404.2 FINAL ==========")
print(
    "CONTACT_REDUCTION:",
    report["contact_reduction"],
)
print(
    "OVER_1MM_REDUCTION:",
    report["over_1mm_reduction"],
)
print("ORIGINAL_XML_MODIFIED: False")
print("FULL_SCENE_STATE_RECOVERED: False")
print("COORDINATE_ALIGNMENT_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
