import os
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

START_REPORT = ROOT / "b386_8_65_start_pose_report.json"
IK_REPORT = ROOT / "b386_8_74/pregrasp_report.json"

OUT = ROOT / "b386_8_75"
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file()
assert START_REPORT.is_file()
assert IK_REPORT.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in names
]

qids = np.array([
    int(m.jnt_qposadr[jid])
    for jid in jids
])

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in names
]

obj_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

robot_base = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "base"
)

fixed = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

moving = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

def is_robot_body(body_id):
    body_id = int(body_id)

    while body_id > 0:
        if body_id == robot_base:
            return True

        body_id = int(m.body_parentid[body_id])

    return False

robot_geoms = {
    i for i in range(m.ngeom)
    if is_robot_body(m.geom_bodyid[i])
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == obj_body
}

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid)
        )
        or f"geom_{gid}"
    )

start_report = json.loads(
    START_REPORT.read_text(encoding="utf-8")
)

matches = [
    x for x in start_report["valid"]
    if x["episode"] == 27
]

assert len(matches) == 1

start_state = np.asarray(
    matches[0]["start_state"],
    dtype=float
)

q_start = np.zeros(6)
q_start[:5] = np.deg2rad(start_state[:5])

grip_lo, grip_hi = m.actuator_ctrlrange[aids[5]]

q_start[5] = (
    grip_lo
    + np.clip(start_state[5], 0, 100) / 100
    * (grip_hi - grip_lo)
)

ik_report = json.loads(
    IK_REPORT.read_text(encoding="utf-8")
)

candidates = [
    row for row in ik_report["results"]
    if row["seed"] in ("EP27_IK_MID", "EP27_START")
    and row["pass"]
]

assert len(candidates) == 2, (
    "EXPECTED_TWO_VALID_PREGRASP_CANDIDATES"
)

def tip_center():
    a = np.mean(
        d.geom_xpos[fixed],
        axis=0
    )

    b = np.mean(
        d.geom_xpos[moving],
        axis=0
    )

    return (a + b) / 2

def check_contacts():
    bad = []

    for k in range(d.ncon):
        c = d.contact[k]

        # 允许正常桌面接触和微小数值穿透。
        if c.dist >= -0.0005:
            continue

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        # 忽略包装物与桌面的正常支撑接触。
        names_pair = {geom_name(g1), geom_name(g2)}

        if (
            "b386_table" in names_pair
            and (g1 in object_geoms or g2 in object_geoms)
        ):
            continue

        r1 = g1 in robot_geoms
        r2 = g2 in robot_geoms
        o1 = g1 in object_geoms
        o2 = g2 in object_geoms

        if (r1 and o2) or (r2 and o1):
            category = "ROBOT_OBJECT"
        elif r1 and r2:
            category = "ROBOT_SELF"
        elif r1 or r2:
            category = "ROBOT_ENVIRONMENT"
        elif o1 or o2:
            category = "OBJECT_ENVIRONMENT"
        else:
            category = "OTHER"

        bad.append({
            "category": category,
            "geoms": [geom_name(g1), geom_name(g2)],
            "penetration_mm": round(
                -float(c.dist) * 1000, 4
            ),
        })

    return bad

print("========== B386.8.75 PATH COLLISION CHECK ==========")

print("SCENE:", SCENE.name)
print("START_EPISODE: 27")
print("PATH_SAMPLES: 101")
print("PHYSICS_STEPS: 0")
print("ACTIVE_SCALE: 0.0")

print(
    "START_ARM_DEG:",
    np.round(start_state[:5], 3).tolist()
)

all_results = []

for item in candidates:

    q_target = np.zeros(6)

    q_target[:5] = np.deg2rad(
        item["joint_deg"]
    )

    q_target[5] = 0.75

    print("\n===== PATH:", item["seed"], "=====")

    failures = []
    max_penetration = 0.0
    min_target_distance = float("inf")

    mujoco.mj_resetData(m, d)

    # resetData 后必须更新世界坐标。
    mujoco.mj_forward(m, d)

    obj_position = d.xpos[obj_body].copy()

    assert np.allclose(
        obj_position,
        [0.32, -0.032857, 0.153],
        atol=0.002
    ), f"UNEXPECTED_OBJECT_POSITION: {obj_position}"

    print(
        "TARGET_OBJECT_XYZ:",
        np.round(obj_position, 6).tolist()
    )

    target_xyz = (
        obj_position
        + np.array([0.0, 0.0, 0.07])
    )

    for step in range(101):

        alpha = step / 100

        q = (
            (1 - alpha) * q_start
            + alpha * q_target
        )

        d.qpos[qids] = q
        d.qvel[:] = 0

        mujoco.mj_forward(m, d)

        dist = float(
            np.linalg.norm(
                tip_center() - target_xyz
            )
        )

        min_target_distance = min(
            min_target_distance,
            dist
        )

        bad = check_contacts()

        if bad:
            worst = max(
                x["penetration_mm"]
                for x in bad
            )

            max_penetration = max(
                max_penetration,
                worst
            )

            failures.append({
                "sample": step,
                "alpha": alpha,
                "contacts": bad,
            })

    print(
        "COLLISION_SAMPLES:",
        len(failures)
    )

    print(
        "MAX_PENETRATION_MM:",
        round(max_penetration, 4)
    )

    print(
        "END_TARGET_ERROR_CM:",
        round(dist * 100, 4)
    )

    if failures:
        print(
            "FIRST_COLLISION_SAMPLE:",
            failures[0]["sample"]
        )

        print(
            "FIRST_COLLISION_CONTACTS:",
            failures[0]["contacts"][:5]
        )
    else:
        print("FIRST_COLLISION_SAMPLE: NONE")

    passed = (
        not failures
        and dist < 0.01
    )

    print("PATH_STATIC_CHECK_PASS:", passed)

    all_results.append({
        "seed": item["seed"],
        "collision_samples": len(failures),
        "max_penetration_mm": max_penetration,
        "end_target_error_cm": dist * 100,
        "static_check_pass": bool(passed),
        "failures": failures,
    })

print("\n===== FINAL REPORT =====")

print("CANDIDATE_PATHS:", len(all_results))

print(
    "STATIC_PATHS_PASS:",
    sum(x["static_check_pass"] for x in all_results)
)

for row in all_results:
    print(
        "SEED:", row["seed"],
        "COLLISION_SAMPLES:",
        row["collision_samples"],
        "MAX_PENETRATION_MM:",
        round(row["max_penetration_mm"], 4),
        "STATIC_PASS:",
        row["static_check_pass"]
    )

output = OUT / "path_collision_report.json"

output.write_text(
    json.dumps(
        {
            "stage": "B386.8.75",
            "results": all_results,
            "active_scale": 0.0,
            "physics_steps": 0,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("REPORT_SAVED:", output)

print("INTERPOLATION: JOINT_SPACE_LINEAR")
print("CONTINUOUS_PATH_PROVEN: NO")
print("DYNAMIC_PATH_VALIDATED: NO")
print("REAL_JOINT_MAPPING_CALIBRATED: NO")

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("XML_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_75_COMPLETE")
