import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b394_mujoco/b394_2_rl_env")

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

DATA = ROOT / "B394_2_3_BASELINE.npz"

assert SCENE.exists()
assert DATA.exists()

baseline = np.load(DATA)

controls = baseline["controls"]
initial_qpos = baseline["initial_qpos"]
initial_qvel = baseline["initial_qvel"]
initial_ctrl = baseline["initial_ctrl"]
initial_time = float(baseline["initial_time"])

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert controls.shape == (1400, 6)
assert initial_qpos.shape == d.qpos.shape
assert initial_qvel.shape == d.qvel.shape
assert initial_ctrl.shape == d.ctrl.shape

d.qpos[:] = initial_qpos
d.qvel[:] = initial_qvel
d.ctrl[:] = initial_ctrl
d.time = initial_time

mujoco.mj_forward(m, d)

object_body = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

gripper_body = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_BODY,
    "gripper"
)

object_geom = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

table_geom = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_table"
)

assert min(
    object_body,
    gripper_body,
    object_geom,
    table_geom
) >= 0

initial_object_z = float(
    d.xpos[object_body, 2]
)

initial_gripper_z = float(
    d.xpos[gripper_body, 2]
)

def corners(m, d, gid):
    assert int(m.geom_type[gid]) == int(
        mujoco.mjtGeom.mjGEOM_BOX
    )

    center = d.geom_xpos[gid].copy()
    R = d.geom_xmat[gid].reshape(3, 3).copy()
    half = m.geom_size[gid].copy()

    local = np.array([
        [sx * half[0], sy * half[1], sz * half[2]]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ])

    return center[None, :] + local @ R.T

rows = []
non_object_contact_pairs = set()
target_contact_frames = 0

for step, ctrl in enumerate(controls):

    d.ctrl[:] = ctrl

    mujoco.mj_step(m, d)

    object_z = float(
        d.xpos[object_body, 2]
    )

    gripper_z = float(
        d.xpos[gripper_body, 2]
    )

    clearance_mm = (
        np.min(corners(m, d, object_geom)[:, 2])
        - np.max(corners(m, d, table_geom)[:, 2])
    ) * 1000.0

    fixed = 0
    moving = 0
    table = 0
    target_collision = False

    for contact in d.contact[:d.ncon]:

        if contact.dist > 0:
            continue

        a = int(contact.geom1)
        b = int(contact.geom2)

        name_a = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                a
            ) or f"ID_{a}"
        )

        name_b = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                b
            ) or f"ID_{b}"
        )

        names = (name_a, name_b)

        if (
            "b386_visual_bin2_near" in names
            and object_geom not in (a, b)
        ):
            target_collision = True

        if object_geom not in (a, b):
            non_object_contact_pairs.add(
                tuple(sorted(names))
            )
            continue

        other = b if a == object_geom else a

        if other == table_geom:
            table += 1

        other_name = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                other
            ) or ""
        )

        if other_name.startswith("fixed_jaw"):
            fixed += 1

        if other_name.startswith("moving_jaw"):
            moving += 1

    if target_collision:
        target_contact_frames += 1

    rows.append({
        "step": step + 1,
        "time_s": float(d.time),
        "object_dz_mm": (
            object_z - initial_object_z
        ) * 1000.0,
        "gripper_dz_mm": (
            gripper_z - initial_gripper_z
        ) * 1000.0,
        "clearance_mm": float(clearance_mm),
        "fixed_contacts": fixed,
        "moving_contacts": moving,
        "table_contacts": table,
    })

hold = [
    r for r in rows
    if r["time_s"] >= 6.0
]

assert len(hold) >= 190

final = rows[-1]

hold_dual_ratio = sum(
    r["fixed_contacts"] > 0
    and r["moving_contacts"] > 0
    for r in hold
) / len(hold)

hold_table_free_ratio = sum(
    r["table_contacts"] == 0
    for r in hold
) / len(hold)

min_hold_clearance = min(
    r["clearance_mm"]
    for r in hold
)

# Previously measured B393.18 case B result.
reference_object_dz = 12.270636846899317
reference_gripper_dz = 9.771457872497031

object_error = abs(
    final["object_dz_mm"] - reference_object_dz
)

gripper_error = abs(
    final["gripper_dz_mm"] - reference_gripper_dz
)

# 1 mm replay tolerance is an engineering screening criterion.
replay_match = (
    object_error <= 1.0
    and gripper_error <= 1.0
)

grasp_screen_pass = all([
    final["object_dz_mm"] >= 10.0,
    min_hold_clearance >= 5.0,
    hold_dual_ratio >= 0.99,
    hold_table_free_ratio >= 0.99,
    target_contact_frames == 0,
    len(non_object_contact_pairs) == 0,
])

report = {
    "stage": "B394.2.3B",
    "steps": len(rows),
    "final_object_dz_mm": final["object_dz_mm"],
    "final_gripper_dz_mm": final["gripper_dz_mm"],
    "object_replay_error_mm": object_error,
    "gripper_replay_error_mm": gripper_error,
    "min_hold_clearance_mm": min_hold_clearance,
    "hold_dual_ratio": hold_dual_ratio,
    "hold_table_free_ratio": hold_table_free_ratio,
    "target_contact_frames": target_contact_frames,
    "non_object_contact_pair_count": len(
        non_object_contact_pairs
    ),
    "non_object_contact_pairs": [
        list(pair)
        for pair in sorted(non_object_contact_pairs)
    ],
    "replay_match": replay_match,
    "grasp_screen_pass": grasp_screen_pass,
    "final_pass": (
        replay_match and grasp_screen_pass
    ),
    "force_closure_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result = ROOT / "B394_2_3B_RESULTS.json"

result.write_text(
    json.dumps(report, indent=2)
)

print("=" * 70)
print("B394.2.3B INDEPENDENT BASELINE REPLAY")
print("=" * 70)

print("STEPS:", len(rows))

print("\n========== REPLAY CONSISTENCY ==========")
print(
    "FINAL_OBJECT_DZ_MM:",
    round(final["object_dz_mm"], 6)
)
print(
    "FINAL_GRIPPER_DZ_MM:",
    round(final["gripper_dz_mm"], 6)
)
print(
    "OBJECT_REPLAY_ERROR_MM:",
    round(object_error, 6)
)
print(
    "GRIPPER_REPLAY_ERROR_MM:",
    round(gripper_error, 6)
)
print("REPLAY_MATCH:", replay_match)

print("\n========== GRASP SCREEN ==========")
print(
    "MIN_HOLD_CLEARANCE_MM:",
    round(min_hold_clearance, 6)
)
print("HOLD_DUAL_RATIO:", hold_dual_ratio)
print(
    "HOLD_TABLE_FREE_RATIO:",
    hold_table_free_ratio
)
print(
    "TARGET_CONTACT_FRAMES:",
    target_contact_frames
)
print(
    "NON_OBJECT_CONTACT_PAIR_COUNT:",
    len(non_object_contact_pairs)
)
print("GRASP_SCREEN_PASS:", grasp_screen_pass)

print("\n========== FINAL SUMMARY ==========")
print("FINAL_PASS:", report["final_pass"])
print("FORCE_CLOSURE_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result)
print("B394.2.3B COMPLETE")
