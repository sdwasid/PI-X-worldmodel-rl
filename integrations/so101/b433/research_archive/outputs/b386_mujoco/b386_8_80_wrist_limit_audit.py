import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_80"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file()
assert DATA.is_file()

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int
)

indices = np.flatnonzero(eps == 27)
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

assert states.shape[1] >= 6
assert actions.shape[1] >= 6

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
    result = mujoco.mj_name2id(m, kind, name)
    assert result >= 0, name
    return int(result)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in names
]

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

lower = np.array([
    max(
        m.jnt_range[j, 0],
        m.actuator_ctrlrange[a, 0],
    )
    for j, a in zip(jids[:5], aids[:5])
])

upper = np.array([
    min(
        m.jnt_range[j, 1],
        m.actuator_ctrlrange[a, 1],
    )
    for j, a in zip(jids[:5], aids[:5])
])

glo, ghi = m.actuator_ctrlrange[aids[5]]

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

gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX, (
    "EXPECTED_BOX_TARGET"
)

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

target_center = d.geom_xpos[gid].copy()
target_size = m.geom_size[gid].copy()

def evaluate(values, clip_wrist):
    center_distances = []
    surface_distances = []
    tip_positions = []

    for row in values:
        q = np.deg2rad(row[:5])

        # 其他四个关节均遵守原始限制。
        q = np.clip(q, lower, upper)

        if not clip_wrist:
            # 仅对纯运动学计算取消 wrist_flex 限幅。
            # 不执行 mj_step，不修改模型关节限制。
            q[3] = np.deg2rad(row[3])

        d.qpos[qids[:5]] = q

        d.qpos[qids[5]] = (
            glo
            + np.clip(row[5], 0, 100) / 100
            * (ghi - glo)
        )

        mujoco.mj_forward(m, d)

        f = np.mean(d.geom_xpos[fixed], axis=0)
        a = np.mean(d.geom_xpos[moving], axis=0)
        tip = (f + a) / 2

        center = d.geom_xpos[gid].copy()
        R = d.geom_xmat[gid].reshape(3, 3)

        # 指尖中心转换到长方体局部坐标。
        local_tip = R.T @ (tip - center)

        # 最近的长方体表面或内部点。
        nearest = np.clip(
            local_tip,
            -target_size,
            target_size,
        )

        center_distances.append(
            np.linalg.norm(tip - center) * 100
        )

        surface_distances.append(
            np.linalg.norm(local_tip - nearest) * 100
        )

        tip_positions.append(tip.copy())

    return {
        "center_cm": np.asarray(center_distances),
        "surface_cm": np.asarray(surface_distances),
        "tips": np.asarray(tip_positions),
    }

print("========== B386.8.80 WRIST LIMIT AUDIT ==========")
print("SCENE:", SCENE.name)
print("EPISODE: 27")
print("FRAMES:", len(indices))
print(
    "TARGET_CENTER_XYZ:",
    np.round(target_center, 5).tolist()
)
print(
    "TARGET_HALF_SIZE_XYZ:",
    np.round(target_size, 5).tolist()
)

all_results = {}

for label, values in [
    ("STATE", states),
    ("ACTION", actions),
]:
    clipped = evaluate(values, clip_wrist=True)
    unclipped = evaluate(values, clip_wrist=False)

    difference = np.linalg.norm(
        clipped["tips"] - unclipped["tips"],
        axis=1,
    ) * 100

    all_results[label] = {
        "clipped_center_min_cm":
            float(clipped["center_cm"].min()),
        "unclipped_center_min_cm":
            float(unclipped["center_cm"].min()),
        "clipped_surface_min_cm":
            float(clipped["surface_cm"].min()),
        "unclipped_surface_min_cm":
            float(unclipped["surface_cm"].min()),
        "max_tip_shift_cm":
            float(difference.max()),
        "median_tip_shift_cm":
            float(np.median(difference)),
        "clipped_closest_frame":
            int(clipped["surface_cm"].argmin()),
        "unclipped_closest_frame":
            int(unclipped["surface_cm"].argmin()),
        "clipped_closest_tip_xyz":
            clipped["tips"][
                clipped["surface_cm"].argmin()
            ].tolist(),
    }

    print(f"\n===== {label} =====")

    for key, value in all_results[label].items():
        if isinstance(value, float):
            print(key.upper() + ":", round(value, 4))
        else:
            print(key.upper() + ":", value)

print("\n===== FINAL REPORT =====")

for label, r in all_results.items():
    print(
        label,
        "CENTER_MIN_CLIPPED_CM:",
        round(r["clipped_center_min_cm"], 4),
        "CENTER_MIN_UNCLIPPED_CM:",
        round(r["unclipped_center_min_cm"], 4),
    )
    print(
        label,
        "SURFACE_MIN_CLIPPED_CM:",
        round(r["clipped_surface_min_cm"], 4),
        "SURFACE_MIN_UNCLIPPED_CM:",
        round(r["unclipped_surface_min_cm"], 4),
    )
    print(
        label,
        "MAX_WRIST_LIMIT_TIP_SHIFT_CM:",
        round(r["max_tip_shift_cm"], 4),
    )

output = OUT / "wrist_limit_audit.json"

output.write_text(
    json.dumps(
        {
            "stage": "B386.8.80",
            "episode": 27,
            "results": all_results,
            "simulation_only": True,
            "active_scale": 0.0,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("REPORT_SAVED:", output)

print("\n===== SAFETY =====")
print("KINEMATICS_ONLY: YES")
print("PHYSICS_STEPS: 0")
print("JOINT_LIMITS_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("\nB386_8_80_COMPLETE")
