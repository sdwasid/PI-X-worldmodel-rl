import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_49_collision_ab"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P44 = ROOT / (
    "b392_mujoco/b392_44_clearance_search/"
    "B392_44_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p44 = json.loads(P44.read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

offsets = [-0.50, -0.25, 0.00]
angles = [45, 20, 18, 17.5, 17, 16.75, 16.5, 16]

all_results = []

def run_model(enhanced):
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)

    jids = [
        mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        for name in joint_names
    ]

    assert all(j >= 0 for j in jids)

    qids = [
        int(m.jnt_qposadr[j])
        for j in jids
    ]

    og = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom"
    )
    assert og >= 0

    ob = int(m.geom_bodyid[og])
    oq = int(m.jnt_qposadr[int(m.body_jntadr[ob])])

    changed = []

    for name in ("moving_jaw_box2", "moving_jaw_box3"):
        gid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM, name
        )
        assert gid >= 0

        original = (
            int(m.geom_contype[gid]),
            int(m.geom_conaffinity[gid])
        )

        if enhanced:
            m.geom_contype[gid] = 1
            m.geom_conaffinity[gid] = 1

        changed.append({
            "geom": name,
            "original": original,
            "current": (
                int(m.geom_contype[gid]),
                int(m.geom_conaffinity[gid])
            )
        })

    def geom_name(gid):
        return (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, gid
            ) or f"GEOM_{gid}"
        )

    def body_name(gid):
        return (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_BODY,
                int(m.geom_bodyid[gid])
            ) or ""
        )

    def classify(gid):
        gn = geom_name(gid).lower()
        bn = body_name(gid).lower()

        if "moving_jaw" in gn or "moving_jaw" in bn:
            return "MOVING"

        if gn.startswith("fixed_jaw"):
            return "FIXED"

        return "OTHER"

    def forward(q):
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0

        d.qpos[qids] = np.deg2rad(q)
        d.qpos[oq:oq+3] = xyz
        d.qpos[oq+3:oq+7] = quat

        mujoco.mj_forward(m, d)

    def get_contacts():
        rows = []

        for c in d.contact[:d.ncon]:
            a = int(c.geom1)
            b = int(c.geom2)

            if og not in (a, b):
                continue

            other = b if a == og else a
            category = classify(other)

            if category == "OTHER":
                continue

            rows.append({
                "category": category,
                "geom": geom_name(other),
                "distance_mm": round(
                    float(c.dist * 1000), 6
                )
            })

        return rows

    results = []

    for offset in offsets:
        matching = [
            r for r in p44["results"]
            if abs(
                r["offset_local_y_mm"] - offset
            ) < 1e-8
        ]

        assert len(matching) == 1

        base_q = np.asarray(
            matching[0]["q_deg"],
            dtype=float
        )

        for angle in angles:
            q = base_q.copy()
            q[5] = angle

            forward(q)
            cs = get_contacts()

            fixed = [
                c for c in cs
                if c["category"] == "FIXED"
            ]

            moving = [
                c for c in cs
                if c["category"] == "MOVING"
            ]

            max_pen = max(
                [0.0] + [
                    max(0.0, -c["distance_mm"])
                    for c in cs
                ]
            )

            results.append({
                "model": (
                    "ENHANCED" if enhanced else "ORIGINAL"
                ),
                "offset_local_y_mm": offset,
                "angle_deg": angle,
                "fixed_count": len(fixed),
                "moving_count": len(moving),
                "max_penetration_mm": max_pen,
                "contacts": cs
            })

    return results, changed

original, original_flags = run_model(False)
enhanced, enhanced_flags = run_model(True)

assert len(original) == len(enhanced)

print("=" * 72)
print("B392.49 ORIGINAL VS ENHANCED COLLISION")
print("=" * 72)

print("\n========== COLLISION FLAGS ==========")
print("ORIGINAL:", original_flags)
print("ENHANCED:", enhanced_flags)

different = []

for a, b in zip(original, enhanced):
    assert (
        a["offset_local_y_mm"] == b["offset_local_y_mm"]
        and a["angle_deg"] == b["angle_deg"]
    )

    changed = (
        a["fixed_count"] != b["fixed_count"]
        or a["moving_count"] != b["moving_count"]
        or abs(
            a["max_penetration_mm"]
            - b["max_penetration_mm"]
        ) > 1e-5
        or a["contacts"] != b["contacts"]
    )

    if changed:
        different.append({
            "original": a,
            "enhanced": b
        })

    print(
        f"OFFSET={a['offset_local_y_mm']:+.2f}",
        f"ANGLE={a['angle_deg']:5.2f}",
        f"ORIG_FIXED={a['fixed_count']}",
        f"ORIG_MOVING={a['moving_count']}",
        f"ORIG_PEN={a['max_penetration_mm']:.4f}",
        f"ENH_FIXED={b['fixed_count']}",
        f"ENH_MOVING={b['moving_count']}",
        f"ENH_PEN={b['max_penetration_mm']:.4f}",
        f"DIFFERENT={changed}"
    )

output = OUT / "B392_49_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.49",
        "original_flags": original_flags,
        "enhanced_flags": enhanced_flags,
        "original": original,
        "enhanced": enhanced,
        "different": different,
        "original_xml_modified": False,
        "static_ab_only": True,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("POSES_PER_MODEL:", len(original))
print("DIFFERENT_POSES:", len(different))
print("ORIGINAL_XML_MODIFIED: False")
print("STATIC_AB_ONLY: True")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.49 COMPLETE")
