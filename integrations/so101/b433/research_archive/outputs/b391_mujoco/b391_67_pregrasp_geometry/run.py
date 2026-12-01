import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b391_mujoco")

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = ROOT / (
    "b391_66_pregrasp/"
    "B391_66_RESULTS.json"
)

OUT = ROOT / "b391_67_pregrasp_geometry"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def gid(name):
    i = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, name
    return int(i)

def gname(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, int(i)
        ) or f"geom_{i}"
    )

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joints
]

assert all(i >= 0 for i in jids)

qids = np.array([
    int(m.jnt_qposadr[i])
    for i in jids
])

og = gid("b386_object_geom")
table = gid("b386_table")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

half = np.asarray(
    m.geom_size[og][:3],
    dtype=float
) * 1000

tip_ids = {
    side: [
        gid(f"{side}_jaw_sph_tip{i}")
        for i in (1, 2, 3)
    ]
    for side in ("fixed", "moving")
}

all_tips = set(
    tip_ids["fixed"] + tip_ids["moving"]
)

record = source["records"][118]

def set_state(q_deg):

    d.qpos[:] = m.qpos0

    d.qpos[qids] = np.deg2rad(
        np.asarray(q_deg, dtype=float)
    )

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )

    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

def sphere_box_signed_gap(point, radius):

    # Signed distance from a sphere to the complete
    # oriented object box, not only its Y-side plane.
    R = d.geom_xmat[og].reshape(3, 3)

    p = (
        R.T @ (
            point - d.geom_xpos[og]
        )
    ) * 1000

    delta = np.abs(p) - half

    outside = np.linalg.norm(
        np.maximum(delta, 0.0)
    )

    inside = min(
        np.max(delta),
        0.0
    )

    return float(
        outside + inside - radius
    )

def geometry(q_deg):

    set_state(q_deg)

    tip_positions = {}
    tip_gaps = {}

    for side, ids in tip_ids.items():

        positions = np.array([
            d.geom_xpos[i].copy() * 1000
            for i in ids
        ])

        gaps = []

        for i in ids:

            gap = sphere_box_signed_gap(
                d.geom_xpos[i],
                float(m.geom_size[i, 0]) * 1000
            )

            gaps.append(gap)

        tip_positions[side] = positions
        tip_gaps[side] = gaps

    all_positions = np.concatenate([
        tip_positions["fixed"],
        tip_positions["moving"]
    ])

    center = np.mean(
        all_positions,
        axis=0
    )

    # Also check actual MuJoCo contacts.
    object_contacts = []

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        if other == table:
            continue

        object_contacts.append({
            "geom": gname(other),
            "is_tip": other in all_tips,
            "distance_mm": float(c.dist) * 1000
        })

    return {
        "center_world_mm": center.tolist(),
        "fixed_gaps_mm": tip_gaps["fixed"],
        "moving_gaps_mm": tip_gaps["moving"],
        "min_tip_gap_mm": float(
            min(
                tip_gaps["fixed"]
                + tip_gaps["moving"]
            )
        ),
        "object_contacts": object_contacts
    }

goal = previous["valid_pregrasp_paths"][0]["q_goal_deg"]
goal_geometry = geometry(goal)

goal_center = np.array(
    goal_geometry["center_world_mm"]
)

results = []

print("=" * 78)
print("B391.67 PREGRASP GEOMETRY AUDIT")
print("=" * 78)

for row in previous["valid_pregrasp_paths"]:

    q_pre = row["q_pre_deg"]
    q_goal = row["q_goal_deg"]

    pre = geometry(q_pre)
    final = geometry(q_goal)

    pre_center = np.array(
        pre["center_world_mm"]
    )

    final_center = np.array(
        final["center_world_mm"]
    )

    displacement = (
        final_center - pre_center
    )

    displacement_norm = float(
        np.linalg.norm(displacement)
    )

    # Object-local approach direction.
    set_state(q_goal)

    R = d.geom_xmat[og].reshape(3, 3)

    approach_local = (
        R.T @ displacement
    )

    approach_norm = max(
        np.linalg.norm(approach_local),
        1e-12
    )

    direction_unit = (
        approach_local / approach_norm
    )

    # This is a diagnostic, not an automatic
    # validity condition for a grasp approach.
    approach_y_fraction = float(
        abs(direction_unit[1])
    )

    pre_tip_clear = (
        pre["min_tip_gap_mm"] >= 3.0
    )

    pre_no_object_contact = (
        len(pre["object_contacts"]) == 0
    )

    displacement_ok = (
        displacement_norm >= 5.0
    )

    # Screening only:
    # a valid pregrasp should have a meaningful
    # separation from the object.
    geometry_screen_pass = (
        pre_tip_clear
        and pre_no_object_contact
        and displacement_ok
    )

    entry = {
        "angle_deg": row["angle_deg"],
        "direction_id": row["direction_id"],
        "q_pre_deg": q_pre,
        "q_goal_deg": q_goal,
        "displacement_mm": displacement.tolist(),
        "displacement_norm_mm": displacement_norm,
        "approach_local_mm": approach_local.tolist(),
        "approach_y_fraction": approach_y_fraction,
        "pre_min_tip_gap_mm":
            pre["min_tip_gap_mm"],
        "pre_fixed_gaps_mm":
            pre["fixed_gaps_mm"],
        "pre_moving_gaps_mm":
            pre["moving_gaps_mm"],
        "pre_object_contacts":
            pre["object_contacts"],
        "pre_tip_clear": bool(pre_tip_clear),
        "pre_no_object_contact":
            bool(pre_no_object_contact),
        "displacement_ok":
            bool(displacement_ok),
        "geometry_screen_pass":
            bool(geometry_screen_pass)
    }

    results.append(entry)

    print(
        f"ANGLE={row['angle_deg']:2d} "
        f"DIR={row['direction_id']:2d} "
        f"DISP={displacement_norm:7.2f}mm "
        f"TIP_GAP={pre['min_tip_gap_mm']:7.2f}mm "
        f"OBJ_CONTACTS="
        f"{len(pre['object_contacts']):2d} "
        f"Y_FRAC={approach_y_fraction:.3f} "
        f"PASS={geometry_screen_pass}"
    )

output = OUT / "B391_67_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.67",
        "frame": 119,
        "seed_height_mm": 20,
        "results": results,
        "tip_clearance_threshold_mm": 3.0,
        "displacement_threshold_mm": 5.0,
        "note": (
            "Geometry screening only. "
            "Does not verify gripper opening, "
            "full-body clearance, approach semantics, "
            "continuous paths or grasp dynamics."
        ),
        "static_only": True,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "TOTAL_CANDIDATES:",
    len(results)
)

print(
    "PRE_TIP_CLEAR:",
    sum(
        r["pre_tip_clear"]
        for r in results
    )
)

print(
    "PRE_NO_OBJECT_CONTACT:",
    sum(
        r["pre_no_object_contact"]
        for r in results
    )
)

print(
    "DISPLACEMENT_OK:",
    sum(
        r["displacement_ok"]
        for r in results
    )
)

print(
    "GEOMETRY_SCREEN_PASS:",
    sum(
        r["geometry_screen_pass"]
        for r in results
    )
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("READ_ONLY_SOURCE=YES")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.67 COMPLETE")
