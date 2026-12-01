import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b386_mujoco/b386_9_80/scene_v13_physical_bins/scene_b386_act70_visual_v13_physical_bins.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = ROOT / "b386_9_81"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0,
    str(Path("outputs/b379_mujoco").resolve())
)

from b379_act_sim_adapter import act_to_mujoco

assert SCENE.is_file()
assert DATA.is_file()

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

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
    dtype=int,
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(eps == 27)
indices = indices[np.argsort(frames[indices])]

states = np.asarray([
    table["observation.state"][int(i)].as_py()
    for i in indices
], dtype=float)

actions = np.asarray([
    table["action"][int(i)].as_py()
    for i in indices
], dtype=float)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.nu == 6
assert abs(m.opt.timestep - 0.005) < 1e-9

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in NAMES
]

aids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in NAMES
])

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

# 确认 actuator 确实控制对应关节。
for name, jid, aid in zip(NAMES, jids, aids):
    driven_joint = int(m.actuator_trnid[aid, 0])
    assert driven_joint == jid, (
        "ACTUATOR_JOINT_MISMATCH",
        name,
        jid,
        driven_joint,
    )

q0 = np.zeros(6)
q0[:5] = np.deg2rad(states[0, :5])

glo, ghi = m.actuator_ctrlrange[aids[5]]
q0[5] = (
    glo
    + np.clip(states[0, 5], 0, 100)
    / 100 * (ghi - glo)
)

mujoco.mj_resetData(m, d)

d.qpos[qids] = q0
d.qvel[:] = 0
d.ctrl[aids] = q0

mujoco.mj_forward(m, d)

for _ in range(100):
    mujoco.mj_step(m, d)

records = []
errors = []

for step, action in enumerate(actions):

    ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float,
    ).reshape(-1)

    assert ctrl.shape == (6,)

    d.ctrl[:] = ctrl

    # 与 B386.8.86 保持一致。
    for _ in range((7, 7, 6)[step % 3]):
        mujoco.mj_step(m, d)

    actual = d.qpos[qids].copy()
    desired = d.ctrl[aids].copy()

    err_deg = np.abs(
        np.rad2deg(actual[:5] - desired[:5])
    )

    errors.append(err_deg)


    object_gid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom"
    )
    assert object_gid >= 0

    contact_info = []

    for k in range(d.ncon):
        c = d.contact[k]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        if g1 == object_gid:
            other = g2
        elif g2 == object_gid:
            other = g1
        else:
            continue

        body_id = int(m.geom_bodyid[other])

        body_name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id
        ) or f"body_{body_id}"

        # 忽略物体与桌面的正常支撑接触。
        if body_name == "world":
            continue

        geom_name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            other
        ) or f"geom_{other}"

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, k, force)

        contact_info.append({
            "body": body_name,
            "geom": geom_name,
            "penetration_mm": round(
                max(0.0, -float(c.dist) * 1000),
                4
            ),
            "normal_force_N": round(
                abs(float(force[0])),
                4
            ),
        })

    object_xyz = d.geom_xpos[object_gid].copy()

    fixed_gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip1"
    )
    moving_gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip1"
    )
    assert fixed_gid >= 0 and moving_gid >= 0

    fixed_xyz = d.geom_xpos[fixed_gid].copy()
    moving_xyz = d.geom_xpos[moving_gid].copy()
    jaw_mid_xyz = (fixed_xyz + moving_xyz) / 2
    jaw_gap_mm = float(
        np.linalg.norm(fixed_xyz - moving_xyz) * 1000
    )


    records.append({
        "step": step + 1,
        "object_contacts": contact_info,
        "object_xyz": object_xyz.tolist(),
        "jaw_mid_xyz": jaw_mid_xyz.tolist(),
        "jaw_gap_mm": jaw_gap_mm,
        "action": action.tolist(),
        "actual_deg": np.rad2deg(actual[:5]).tolist(),
        "target_deg": np.rad2deg(desired[:5]).tolist(),
        "error_deg": err_deg.tolist(),
    })

errors = np.asarray(errors)

print("========== B386.9.12 JOINT TRACKING ==========")
print("EPISODE: 27")
print("SCENE: V13_PHYSICAL_BINS")
print("DATASET_FPS: 30")
print("SIM_AVERAGE_HZ: 30")
print("STEPS:", len(records))

print("\n===== PER-JOINT ERRORS =====")

for i, name in enumerate(NAMES[:5]):

    e = errors[:, i]

    worst = int(e.argmax())

    print(
        "JOINT:", name,
        "MAX_DEG:", round(float(e.max()), 4),
        "P95_DEG:", round(float(np.percentile(e, 95)), 4),
        "GT_3DEG_STEPS:", int((e > 3).sum()),
        "WORST_STEP:", worst + 1,
    )

print("\n===== STEPS 90-96 =====")

for record in records[89:96]:

    print(
        "STEP:", record["step"],
        "TARGET_DEG:",
        np.round(record["target_deg"], 3).tolist(),
        "ACTUAL_DEG:",
        np.round(record["actual_deg"], 3).tolist(),
        "ERROR_DEG:",
        np.round(record["error_deg"], 3).tolist(),
    )

worst_step, worst_joint = np.unravel_index(
    np.argmax(errors),
    errors.shape,
)

print("\n===== FINAL REPORT =====")

print("WORST_JOINT:", NAMES[worst_joint])
print("WORST_STEP:", int(worst_step + 1))
print(
    "WORST_ERROR_DEG:",
    round(float(errors[worst_step, worst_joint]), 4),
)

print(
    "WORST_TARGET_DEG:",
    round(
        records[worst_step]["target_deg"][worst_joint],
        4,
    ),
)

print(
    "WORST_ACTUAL_DEG:",
    round(
        records[worst_step]["actual_deg"][worst_joint],
        4,
    ),
)

jid = jids[worst_joint]
aid = aids[worst_joint]

print(
    "JOINT_RANGE_DEG:",
    np.round(np.rad2deg(m.jnt_range[jid]), 4).tolist(),
)

print(
    "ACTUATOR_RANGE_DEG:",
    np.round(
        np.rad2deg(m.actuator_ctrlrange[aid]),
        4,
    ).tolist(),
)

print(
    "ACTUATOR_GEAR:",
    m.actuator_gear[aid].tolist(),
)

print(
    "ACTUATOR_KP:",
    float(m.actuator_gainprm[aid, 0]),
)

output = OUT / "joint_tracking_report.json"

output.write_text(
    json.dumps({
        "stage": "B386.9.12",
        "worst_joint": NAMES[worst_joint],
        "worst_step": int(worst_step + 1),
        "worst_error_deg":
            float(errors[worst_step, worst_joint]),
        "records": records,
        "simulation_only": True,
        "active_scale": 0.0,
    }, indent=2),
    encoding="utf-8",
)

print("REPORT_SAVED:", output)

print("\n===== SAFETY =====")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_87_COMPLETE")
