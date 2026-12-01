import os
import json
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_76"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

START_REPORT = ROOT / "b386_8_65_start_pose_report.json"
PATH_REPORT = ROOT / "b386_8_75/path_collision_report.json"
PREGRASP_REPORT = ROOT / "b386_8_74/pregrasp_report.json"

for p in (
    SCENE,
    START_REPORT,
    PATH_REPORT,
    PREGRASP_REPORT,
):
    assert p.is_file(), f"MISSING: {p}"

start_data = json.loads(
    START_REPORT.read_text(encoding="utf-8")
)

path_data = json.loads(
    PATH_REPORT.read_text(encoding="utf-8")
)

pregrasp_data = json.loads(
    PREGRASP_REPORT.read_text(encoding="utf-8")
)

starts = [
    x for x in start_data["valid"]
    if x["episode"] == 27
]

paths = [
    x for x in path_data["results"]
    if x["seed"] == "EP27_START"
    and x["static_check_pass"]
]

targets = [
    x for x in pregrasp_data["results"]
    if x["seed"] == "EP27_START"
    and x["pass"]
]

assert len(starts) == 1
assert len(paths) == 1
assert len(targets) == 1

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in NAMES
]

aids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in NAMES
])

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

assert m.nu == 6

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

object_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

base_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "base"
)

def is_robot_body(bid):
    bid = int(bid)

    while bid > 0:
        if bid == base_body:
            return True
        bid = int(m.body_parentid[bid])

    return False

robot_geoms = {
    i for i in range(m.ngeom)
    if is_robot_body(m.geom_bodyid[i])
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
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

def tip_center():
    f = np.mean(d.geom_xpos[fixed], axis=0)
    a = np.mean(d.geom_xpos[moving], axis=0)
    return (f + a) / 2

def bad_contacts():
    result = []

    for k in range(d.ncon):
        c = d.contact[k]

        # 允许极小数值穿透。
        if float(c.dist) >= -0.0005:
            continue

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        pair = {geom_name(g1), geom_name(g2)}

        # 包装物与桌面的正常支撑接触。
        if (
            "b386_table" in pair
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

        result.append({
            "category": category,
            "geoms": [geom_name(g1), geom_name(g2)],
            "penetration_mm": round(
                -float(c.dist) * 1000, 4
            ),
        })

    return result

start = np.asarray(
    starts[0]["start_state"],
    dtype=float
)

q_start = np.zeros(6)

q_start[:5] = np.deg2rad(start[:5])

glo, ghi = m.actuator_ctrlrange[aids[5]]

q_start[5] = (
    glo
    + np.clip(start[5], 0, 100) / 100
    * (ghi - glo)
)

q_target = np.zeros(6)

q_target[:5] = np.deg2rad(
    targets[0]["joint_deg"]
)

q_target[5] = 0.75

for i, jid in enumerate(jids):
    low = max(
        m.jnt_range[jid, 0],
        m.actuator_ctrlrange[aids[i], 0]
    )
    high = min(
        m.jnt_range[jid, 1],
        m.actuator_ctrlrange[aids[i], 1]
    )

    assert low <= q_start[i] <= high
    assert low <= q_target[i] <= high

print("========== B386.8.76 DYNAMIC PREGRASP ==========")
print("SCENE:", SCENE.name)
print("START_EPISODE: 27")
print("TARGET_SEED: EP27_START")
print("ACTIVE_SCALE: 0.0")
print("ACT_INFERENCE: NO")
print("PPO_RESIDUAL: ALL_ZERO")

print("\n===== INITIALIZATION =====")

mujoco.mj_resetData(m, d)

d.qpos[qids] = q_start
d.qvel[:] = 0
d.ctrl[aids] = q_start

mujoco.mj_forward(m, d)

initial_object = d.xpos[object_body].copy()

# 起始姿态稳定。
for _ in range(100):
    mujoco.mj_step(m, d)

mujoco.mj_forward(m, d)

start_error = float(np.max(
    np.abs(np.rad2deg(
        d.qpos[qids[:5]] - q_start[:5]
    ))
))

print(
    "START_TRACK_ERROR_DEG:",
    round(start_error, 5)
)

assert start_error < 3.0, "START_UNSTABLE"

settled_object = d.xpos[object_body].copy()

target_xyz = (
    settled_object
    + np.array([0.0, 0.0, 0.07])
)

print(
    "TARGET_XYZ:",
    np.round(target_xyz, 5).tolist()
)

print(
    "START_TIP_DISTANCE_CM:",
    round(
        np.linalg.norm(
            tip_center() - target_xyz
        ) * 100,
        4
    )
)

records = []
collision_events = []

# 100段轨迹，每段10个物理步。
SEGMENTS = 100
STEPS_PER_SEGMENT = 10
HOLD_STEPS = 100

aborted = False

for segment in range(1, SEGMENTS + 1):
    alpha = segment / SEGMENTS

    desired = (
        (1 - alpha) * q_start
        + alpha * q_target
    )

    d.ctrl[aids] = desired

    for _ in range(STEPS_PER_SEGMENT):
        mujoco.mj_step(m, d)

        bad = bad_contacts()

        if bad:
            collision_events.append({
                "segment": segment,
                "contacts": bad[:10],
            })

            # 检测到明显穿透就停止本次试验。
            aborted = True
            break

    error = float(np.max(
        np.abs(np.rad2deg(
            d.qpos[qids[:5]] - desired[:5]
        ))
    ))

    dist = float(np.linalg.norm(
        tip_center() - target_xyz
    ))

    object_xyz = d.xpos[object_body].copy()

    drift = float(np.linalg.norm(
        object_xyz[:2]
        - settled_object[:2]
    ))

    row = {
        "segment": segment,
        "alpha": alpha,
        "tracking_error_deg": error,
        "tip_target_distance_cm": dist * 100,
        "object_xy_drift_mm": drift * 1000,
        "object_xyz": object_xyz.tolist(),
    }

    records.append(row)

    if segment in (1, 20, 40, 60, 80, 100):
        print(
            "SEGMENT:", segment,
            "TIP_ERROR_CM:",
            round(dist * 100, 4),
            "TRACK_ERROR_DEG:",
            round(error, 4),
            "OBJECT_DRIFT_MM:",
            round(drift * 1000, 4),
        )

    if aborted:
        print(
            "ABORTED_AT_SEGMENT:",
            segment
        )
        break

# 到达目标后保持不动。
if not aborted:
    d.ctrl[aids] = q_target

    for _ in range(HOLD_STEPS):
        mujoco.mj_step(m, d)

        bad = bad_contacts()

        if bad:
            collision_events.append({
                "phase": "HOLD",
                "contacts": bad[:10],
            })
            aborted = True
            break

mujoco.mj_forward(m, d)

final_error_deg = float(np.max(
    np.abs(np.rad2deg(
        d.qpos[qids[:5]] - q_target[:5]
    ))
))

final_tip_error_cm = float(
    np.linalg.norm(
        tip_center() - target_xyz
    ) * 100
)

final_object = d.xpos[object_body].copy()

final_drift_mm = float(
    np.linalg.norm(
        final_object[:2]
        - settled_object[:2]
    ) * 1000
)

max_tracking_deg = max(
    (r["tracking_error_deg"] for r in records),
    default=float("nan")
)

passed = bool(
    not aborted
    and len(records) == SEGMENTS
    and final_error_deg < 3.0
    and final_tip_error_cm < 1.0
    and final_drift_mm < 5.0
)

print("\n===== B386.8.76 FINAL REPORT =====")

print("SEGMENTS_COMPLETED:", len(records))
print("REQUESTED_SEGMENTS:", SEGMENTS)

print(
    "MAX_TRACKING_ERROR_DEG:",
    round(max_tracking_deg, 4)
)

print(
    "FINAL_TRACKING_ERROR_DEG:",
    round(final_error_deg, 4)
)

print(
    "FINAL_TIP_TARGET_ERROR_CM:",
    round(final_tip_error_cm, 4)
)

print(
    "FINAL_OBJECT_XY_DRIFT_MM:",
    round(final_drift_mm, 4)
)

print(
    "COLLISION_EVENTS:",
    len(collision_events)
)

print(
    "FIRST_COLLISION:",
    collision_events[0]
    if collision_events else "NONE"
)

print(
    "DYNAMIC_PREGRASP_PASS:",
    passed
)

report = {
    "stage": "B386.8.76",
    "scene": str(SCENE),
    "start_episode": 27,
    "target_seed": "EP27_START",
    "records": records,
    "collision_events": collision_events,
    "final_tracking_error_deg": final_error_deg,
    "final_tip_target_error_cm": final_tip_error_cm,
    "final_object_xy_drift_mm": final_drift_mm,
    "dynamic_pregrasp_pass": passed,
    "active_scale": 0.0,
    "simulation_only": True,
    "act_inference": False,
    "ppo_training": False,
}

report_path = OUT / (
    "dynamic_pregrasp_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".json"
)

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("REPORT_SAVED:", report_path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("REAL_HARDWARE_VALIDATED: NO")

print("\nB386_8_76_COMPLETE")
