import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_86"
OUT.mkdir(parents=True, exist_ok=True)

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"

SCENES = {
    "V6": BASE / "scene_b386_act70_visual_v6.xml",
    "V7": BASE / "scene_b386_act70_visual_v7.xml",
}

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

sys.path.insert(
    0,
    str(Path("outputs/b379_mujoco").resolve())
)

from b379_act_sim_adapter import act_to_mujoco

EPISODE = 27
PHYSICS_STEPS_PER_ACTION = 10  # 原始基线；实际使用7/7/6步

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

for path in SCENES.values():
    assert path.is_file(), path

assert DATA.is_file(), DATA

print("========== B386.8.86 FULL DEMO REPLAY ==========")

columns = [
    "episode_index",
    "observation.state",
    "action",
]

schema = pq.read_schema(DATA)

if "frame_index" in schema.names:
    columns.append("frame_index")

table = pq.read_table(DATA, columns=columns)

episodes = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(episodes == EPISODE)

assert len(indices) > 0

if "frame_index" in columns:
    frames = np.asarray(
        table["frame_index"].to_numpy(),
        dtype=int,
    )
    indices = indices[np.argsort(frames[indices])]

states = np.asarray(
    [
        table["observation.state"][int(i)].as_py()
        for i in indices
    ],
    dtype=float,
)

actions = np.asarray(
    [
        table["action"][int(i)].as_py()
        for i in indices
    ],
    dtype=float,
)

assert actions.shape == (len(indices), 6)
assert states.shape[1] >= 6
assert np.isfinite(actions).all()
assert np.isfinite(states).all()

print("EPISODE:", EPISODE)
print("ACTIONS:", len(actions))
print("PHYSICS_STEPS_PER_ACTION:", PHYSICS_STEPS_PER_ACTION)
print("SCENES:", list(SCENES))
print("ACTIVE_SCALE: 0.0")

def run_scene(label, scene):

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)

    assert m.nu == 6

    def get_id(kind, name):
        result = mujoco.mj_name2id(m, kind, name)
        assert result >= 0, name
        return int(result)

    jids = [
        get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in NAMES
    ]

    aids = np.asarray([
        get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in NAMES
    ])

    qids = np.asarray([
        int(m.jnt_qposadr[j])
        for j in jids
    ])

    fixed = {
        get_id(
            mujoco.mjtObj.mjOBJ_GEOM,
            f"fixed_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    }

    moving = {
        get_id(
            mujoco.mjtObj.mjOBJ_GEOM,
            f"moving_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    }

    obj_id = get_id(
        mujoco.mjtObj.mjOBJ_BODY,
        "b386_object"
    )

    base_id = get_id(
        mujoco.mjtObj.mjOBJ_BODY,
        "base"
    )

    def is_robot_body(body):
        body = int(body)

        while body > 0:
            if body == base_id:
                return True
            body = int(m.body_parentid[body])

        return False

    robot_geoms = {
        i for i in range(m.ngeom)
        if is_robot_body(m.geom_bodyid[i])
    }

    object_geoms = {
        i for i in range(m.ngeom)
        if int(m.geom_bodyid[i]) == obj_id
    }

    def tip_center():
        f = np.mean(
            d.geom_xpos[list(fixed)],
            axis=0
        )
        a = np.mean(
            d.geom_xpos[list(moving)],
            axis=0
        )
        return (f + a) / 2

    def contact_status():
        touched = False
        fixed_touch = False
        moving_touch = False
        max_penetration_mm = 0.0

        for k in range(d.ncon):

            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            if g1 in object_geoms and g2 in robot_geoms:
                other = g2
            elif g2 in object_geoms and g1 in robot_geoms:
                other = g1
            else:
                continue

            if float(c.dist) > 0.0005:
                continue

            touched = True

            max_penetration_mm = max(
                max_penetration_mm,
                max(0.0, -float(c.dist) * 1000)
            )

            name = (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    other
                )
                or ""
            )

            if other in fixed or "fixed_jaw" in name:
                fixed_touch = True

            if other in moving or "moving_jaw" in name:
                moving_touch = True

        return (
            touched,
            fixed_touch and moving_touch,
            max_penetration_mm,
        )

    q_start = np.zeros(6)

    q_start[:5] = np.deg2rad(states[0, :5])

    glo, ghi = m.actuator_ctrlrange[aids[5]]

    q_start[5] = (
        glo
        + np.clip(states[0, 5], 0, 100)
        / 100 * (ghi - glo)
    )

    for i, (jid, aid) in enumerate(zip(jids, aids)):
        lo = max(
            m.jnt_range[jid, 0],
            m.actuator_ctrlrange[aid, 0],
        )
        hi = min(
            m.jnt_range[jid, 1],
            m.actuator_ctrlrange[aid, 1],
        )
        assert lo <= q_start[i] <= hi, (
            "INITIAL_POSE_OUT_OF_RANGE",
            NAMES[i]
        )

    mujoco.mj_resetData(m, d)

    d.qpos[qids] = q_start
    d.qvel[:] = 0
    d.ctrl[aids] = q_start

    mujoco.mj_forward(m, d)

    for _ in range(100):
        mujoco.mj_step(m, d)

    mujoco.mj_forward(m, d)

    initial_object = d.xpos[obj_id].copy()

    initial_distance = float(
        np.linalg.norm(
            tip_center() - initial_object
        ) * 100
    )

    records = []
    contact_steps = 0
    dual_contact_steps = 0
    clipped_steps = 0
    max_penetration = 0.0
    max_tracking = 0.0

    print(f"\n===== {label} =====")
    print("SCENE:", scene.name)
    print(
        "OBJECT_INITIAL_XYZ:",
        np.round(initial_object, 5).tolist()
    )
    print(
        "INITIAL_TIP_DISTANCE_CM:",
        round(initial_distance, 4)
    )

    for step, action in enumerate(actions):

        ctrl = np.asarray(
            act_to_mujoco(action, m),
            dtype=float
        ).reshape(-1)

        assert ctrl.shape == (m.nu,)
        assert np.isfinite(ctrl).all()

        lo = m.actuator_ctrlrange[:, 0]
        hi = m.actuator_ctrlrange[:, 1]

        if np.any(
            (ctrl < lo - 1e-8) |
            (ctrl > hi + 1e-8)
        ):
            clipped_steps += 1

        d.ctrl[:] = np.clip(ctrl, lo, hi)

        touched_this_action = False
        dual_this_action = False

        for _ in range((7, 7, 6)[step % 3]):

            mujoco.mj_step(m, d)

            touched, dual, penetration = contact_status()

            touched_this_action |= touched
            dual_this_action |= dual

            max_penetration = max(
                max_penetration,
                penetration,
            )

        mujoco.mj_forward(m, d)

        contact_steps += int(touched_this_action)
        dual_contact_steps += int(dual_this_action)

        obj = d.xpos[obj_id].copy()

        distance = float(
            np.linalg.norm(
                tip_center() - obj
            ) * 100
        )

        drift = float(
            np.linalg.norm(
                obj[:2] - initial_object[:2]
            ) * 1000
        )

        lift = float(
            (obj[2] - initial_object[2]) * 100
        )

        tracking = float(
            np.rad2deg(
                np.max(
                    np.abs(
                        d.qpos[qids[:5]]
                        - d.ctrl[aids[:5]]
                    )
                )
            )
        )

        max_tracking = max(max_tracking, tracking)

        records.append({
            "step": step,
            "distance_cm": distance,
            "drift_mm": drift,
            "lift_cm": lift,
            "tracking_error_deg": tracking,
            "contact": bool(touched_this_action),
            "dual_contact": bool(dual_this_action),
        })

        if (step + 1) in (
            1, 90, 150, 200, 250, 300, len(actions)
        ):
            print(
                "STEP:", step + 1,
                "DISTANCE_CM:", round(distance, 4),
                "TRACK_ERROR_DEG:", round(tracking, 3),
                "CONTACT:", touched_this_action,
                "DUAL:", dual_this_action,
                "DRIFT_MM:", round(drift, 3),
            )

    dist = np.asarray(
        [r["distance_cm"] for r in records]
    )

    drift = np.asarray(
        [r["drift_mm"] for r in records]
    )

    lift = np.asarray(
        [r["lift_cm"] for r in records]
    )

    result = {
        "scene": label,
        "episode": EPISODE,
        "actions": len(actions),
        "initial_distance_cm": initial_distance,
        "min_distance_cm": float(dist.min()),
        "closest_step": int(dist.argmin()) + 1,
        "final_distance_cm": float(dist[-1]),
        "contact_steps": contact_steps,
        "dual_contact_steps": dual_contact_steps,
        "max_object_xy_drift_mm": float(drift.max()),
        "max_object_lift_cm": float(max(0, lift.max())),
        "max_tracking_error_deg": max_tracking,
        "max_robot_object_penetration_mm": max_penetration,
        "post_adapter_out_of_range_steps": clipped_steps,
        "records": records,
    }

    return result


results = {}

for name, scene in SCENES.items():
    results[name] = run_scene(name, scene)

v6 = results["V6"]
v7 = results["V7"]

print("\n===== B386.8.86 FINAL REPORT =====")

print("EPISODE:", EPISODE)
print("ACTIONS:", len(actions))

for name, r in results.items():

    print(f"\nSCENE: {name}")

    print(
        "MIN_TIP_DISTANCE_CM:",
        round(r["min_distance_cm"], 4)
    )

    print(
        "CLOSEST_STEP:",
        r["closest_step"]
    )

    print(
        "FINAL_TIP_DISTANCE_CM:",
        round(r["final_distance_cm"], 4)
    )

    print(
        "ROBOT_OBJECT_CONTACT_STEPS:",
        r["contact_steps"]
    )

    print(
        "DUAL_CONTACT_STEPS:",
        r["dual_contact_steps"]
    )

    print(
        "MAX_OBJECT_XY_DRIFT_MM:",
        round(r["max_object_xy_drift_mm"], 4)
    )

    print(
        "MAX_OBJECT_LIFT_CM:",
        round(r["max_object_lift_cm"], 4)
    )

    print(
        "MAX_TRACKING_ERROR_DEG:",
        round(r["max_tracking_error_deg"], 4)
    )

    print(
        "MAX_ROBOT_OBJECT_PENETRATION_MM:",
        round(r["max_robot_object_penetration_mm"], 4)
    )

print("\n===== V7 VS V6 =====")

print(
    "MIN_DISTANCE_IMPROVEMENT_CM:",
    round(
        v6["min_distance_cm"]
        - v7["min_distance_cm"],
        4
    )
)

print(
    "V7_CONTACT_STEPS_INCREASE:",
    v7["contact_steps"]
    - v6["contact_steps"]
)

print(
    "V7_DUAL_CONTACT_STEPS_INCREASE:",
    v7["dual_contact_steps"]
    - v6["dual_contact_steps"]
)

print(
    "V7_MAX_LIFT_CM:",
    round(v7["max_object_lift_cm"], 4)
)

print("TIMING_CALIBRATED: NO")
print("REAL_SIM_COORDINATES_CALIBRATED: NO")
print("ADAPTER_INTERNAL_CLIPPING_AUDITED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

path = OUT / "full_demo_replay_comparison.json"

path.write_text(
    json.dumps({
        "stage": "B386.8.86",
        "physics_steps_per_action":
            PHYSICS_STEPS_PER_ACTION,
        "results": results,
        "simulation_only": True,
        "active_scale": 0.0,
    }, indent=2),
    encoding="utf-8"
)

print("REPORT_SAVED:", path)

print("\nB386_8_84_COMPLETE")
