import os
import sys
import json
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

HOME = Path.home()
OUT = Path("outputs/b386_mujoco/b386_8_72")
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0,
    str(Path("outputs/b386_mujoco").resolve())
)

SCENE = (
    HOME / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

DATA = (
    HOME / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file()
assert DATA.is_file()

import b386_reward_env
b386_reward_env.SCENE = SCENE

from b386_act_ppo_joint_env import B386ACTPPOEnv

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

table = pq.read_table(
    DATA,
    columns=["episode_index", "observation.state"]
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

index = int(np.flatnonzero(eps == 27)[0])

start = np.asarray(
    table["observation.state"][index].as_py(),
    dtype=float
)[:6]

print("========== B386.8.72 ACT TRAJECTORY ==========")
print("SCENE:", SCENE.name)
print("START_EPISODE: 27")
print("MAX_STEPS: 90")
print("PPO_RESIDUAL: ALL_ZERO")

env = None
records = []
panels = []

try:
    env = B386ACTPPOEnv(max_steps=90)
    env.sim_residual_scale = 0.0

    m, d = env.model, env.data

    def idx(kind, name):
        result = mujoco.mj_name2id(m, kind, name)
        assert result >= 0, name
        return int(result)

    jids = [
        idx(mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in names
    ]

    qids = np.array([
        int(m.jnt_qposadr[j]) for j in jids
    ])

    aids = np.array([
        idx(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in names
    ])

    fixed = [
        idx(
            mujoco.mjtObj.mjOBJ_GEOM,
            f"fixed_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]

    moving = [
        idx(
            mujoco.mjtObj.mjOBJ_GEOM,
            f"moving_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]

    object_geom = idx(
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom"
    )

    object_body = idx(
        mujoco.mjtObj.mjOBJ_BODY,
        "b386_object"
    )

    object_collision_geoms = {
        k for k in range(m.ngeom)
        if int(m.geom_bodyid[k]) == object_body
        and m.geom_contype[k] != 0
    }

    env.reset(seed=42)

    q = np.zeros(6)
    q[:5] = np.deg2rad(start[:5])

    lo, hi = m.actuator_ctrlrange[aids[5]]
    q[5] = lo + start[5] / 100 * (hi - lo)

    for i, jid in enumerate(jids):
        lower = max(
            m.jnt_range[jid, 0],
            m.actuator_ctrlrange[aids[i], 0]
        )
        upper = min(
            m.jnt_range[jid, 1],
            m.actuator_ctrlrange[aids[i], 1]
        )
        assert lower <= q[i] <= upper, names[i]

    d.qpos[qids] = q
    d.qvel[:] = 0
    d.ctrl[aids] = q

    mujoco.mj_forward(m, d)

    for _ in range(100):
        mujoco.mj_step(m, d)

    assert np.max(
        np.abs(np.rad2deg(d.qpos[qids[:5]] - q[:5]))
    ) < 3.0

    env.act_policy.reset()

    def measure():
        f = np.mean(
            [d.geom_xpos[k] for k in fixed],
            axis=0
        )

        a = np.mean(
            [d.geom_xpos[k] for k in moving],
            axis=0
        )

        tip = (f + a) / 2
        obj = d.xpos[object_body].copy()

        contacts = set()

        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)

            if g1 in object_collision_geoms:
                other = g2
            elif g2 in object_collision_geoms:
                other = g1
            else:
                continue

            if other in fixed or other in moving:
                contacts.add(other)

        return {
            "tip_xyz": tip.tolist(),
            "object_xyz": obj.tolist(),
            "distance_cm": float(
                np.linalg.norm(tip - obj) * 100
            ),
            "gap_mm": float(
                np.linalg.norm(a - f) * 1000
            ),
            "dual": bool(
                any(k in contacts for k in fixed)
                and any(k in contacts for k in moving)
            ),
        }

    def capture(step):
        for camera in ("front", "wrist"):
            env.renderer.update_scene(
                d, camera=f"{camera}_cam"
            )

            img = Image.fromarray(
                env.renderer.render().copy()
            )

            img = img.resize((640, 480))

            panels.append(
                (f"Step {step} / {camera}", img)
            )

    initial = measure()
    initial_z = initial["object_xyz"][2]

    print("\n===== INITIAL =====")
    print("STATE:", np.round(start, 3).tolist())
    print(
        "TIP_OBJECT_DISTANCE_CM:",
        round(initial["distance_cm"], 3)
    )

    capture(0)

    zero = np.zeros(6, dtype=np.float32)
    assert env.action_space.contains(zero)

    for step in range(1, 91):
        obs, reward, terminated, truncated, info = (
            env.step(zero)
        )

        state = measure()

        act = np.asarray(
            info["act_action"],
            dtype=float
        )

        state["step"] = step
        state["act_action"] = act.tolist()
        state["reward"] = float(reward)

        records.append(state)

        if step in (1, 10, 20, 30, 45, 60, 75, 90):
            print(
                "STEP:", step,
                "DIST_CM:",
                round(state["distance_cm"], 3),
                "TIP_GAP_MM:",
                round(state["gap_mm"], 3),
                "ACT_GRIPPER:",
                round(float(act[5]), 3),
                "DUAL:", state["dual"],
                "OBJECT_Z:",
                round(state["object_xyz"][2], 4)
            )

        if step in (30, 60, 90):
            capture(step)

        if terminated or truncated:
            print("EPISODE_ENDED_AT:", step)
            capture(step)
            break

    assert records

    distances = np.asarray([
        r["distance_cm"] for r in records
    ])

    grips = np.asarray([
        r["act_action"][5] for r in records
    ])

    heights = np.asarray([
        r["object_xyz"][2] for r in records
    ])

    best_i = int(np.argmin(distances))

    print("\n===== B386.8.72 FINAL REPORT =====")
    print("STEPS:", len(records))
    print(
        "INITIAL_TIP_DISTANCE_CM:",
        round(initial["distance_cm"], 4)
    )
    print(
        "MIN_TIP_DISTANCE_CM:",
        round(float(distances.min()), 4)
    )
    print(
        "CLOSEST_STEP:",
        records[best_i]["step"]
    )
    print(
        "FINAL_TIP_DISTANCE_CM:",
        round(float(distances[-1]), 4)
    )
    print(
        "GRIPPER_ACTION_FIRST_LAST:",
        np.round(
            [grips[0], grips[-1]], 3
        ).tolist()
    )
    print(
        "DUAL_CONTACT_STEPS:",
        sum(r["dual"] for r in records)
    )
    print(
        "MAX_OBJECT_LIFT_CM:",
        round(
            float((heights.max() - initial_z) * 100),
            4
        )
    )

    report = OUT / "act_trajectory_report.json"

    report.write_text(
        json.dumps({
            "scene": str(SCENE),
            "episode": 27,
            "records": records,
            "active_scale": 0.0,
            "sim_residual_scale": 0.0
        }, indent=2),
        encoding="utf-8"
    )

    rows = (len(panels) + 1) // 2

    sheet = Image.new(
        "RGB", (1280, rows * 510), "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (title, img) in enumerate(panels):
        x = (i % 2) * 640
        y = (i // 2) * 510

        draw.text(
            (x + 10, y + 8),
            title,
            fill="black"
        )
        sheet.paste(img, (x, y + 30))

    image = OUT / "act_trajectory_comparison.png"
    sheet.save(image)

    print("REPORT_SAVED:", report)
    print("IMAGE_SAVED:", image)

    print("\n===== SAFETY =====")
    print("ACTIVE_SCALE: 0.0")
    print("SIM_RESIDUAL_SCALE: 0.0")
    print("PPO_RESIDUAL: ALL_ZERO")
    print("XML_MODIFIED: NO")
    print("ACT_WEIGHTS_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")

    print("\nB386_8_68_COMPLETE")

finally:
    if env is not None:
        env.close()
