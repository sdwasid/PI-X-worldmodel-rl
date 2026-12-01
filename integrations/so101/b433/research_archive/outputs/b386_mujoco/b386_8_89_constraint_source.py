import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b386_mujoco/b386_8_89")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v7.xml"
)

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

episodes = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(episodes == 27)
indices = indices[np.argsort(frames[indices])]

assert len(indices) >= 110

start = np.asarray(
    table["observation.state"][int(indices[0])].as_py(),
    dtype=float,
)

actions = np.asarray(
    [
        table["action"][int(i)].as_py()
        for i in indices[:110]
    ],
    dtype=float,
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def mid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

jids = [
    mid(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in NAMES
]

aids = np.array([
    mid(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in NAMES
])

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

vids = np.array([
    int(m.jnt_dofadr[j])
    for j in jids
])

lift_jid = jids[1]
lift_aid = aids[1]
lift_qid = qids[1]
lift_vid = vids[1]

assert int(m.actuator_trnid[lift_aid, 0]) == lift_jid

q0 = np.zeros(6)
q0[:5] = np.deg2rad(start[:5])

glo, ghi = m.actuator_ctrlrange[aids[5]]

q0[5] = (
    glo
    + np.clip(start[5], 0, 100) / 100
    * (ghi - glo)
)

mujoco.mj_resetData(m, d)
d.qpos[qids] = q0
d.qvel[:] = 0
d.ctrl[aids] = q0

mujoco.mj_forward(m, d)

for _ in range(100):
    mujoco.mj_step(m, d)

print("========== B386.8.89 SHOULDER LIFT DIAGNOSIS ==========")

print("SCENE:", SCENE.name)
print("EPISODE: 27")
print("CONTROL_HZ_AVERAGE: 30")
print("SIM_TIMESTEP:", float(m.opt.timestep))

print("\n===== ACTUATOR CONFIG =====")

print(
    "LIFT_JOINT_RANGE_DEG:",
    np.round(
        np.rad2deg(m.jnt_range[lift_jid]),
        4
    ).tolist()
)

print(
    "LIFT_CTRL_RANGE_DEG:",
    np.round(
        np.rad2deg(m.actuator_ctrlrange[lift_aid]),
        4
    ).tolist()
)

print(
    "LIFT_FORCE_LIMITED:",
    int(m.actuator_forcelimited[lift_aid])
)

print(
    "LIFT_FORCE_RANGE:",
    m.actuator_forcerange[lift_aid].tolist()
)

print(
    "LIFT_KP:",
    float(m.actuator_gainprm[lift_aid, 0])
)

print(
    "LIFT_GEAR:",
    m.actuator_gear[lift_aid].tolist()
)

print(
    "LIFT_DAMPING:",
    float(m.dof_damping[lift_vid])
)

records = []

def contact_pairs():
    result = []

    for k in range(d.ncon):
        c = d.contact[k]

        if float(c.dist) >= -0.0005:
            continue

        names = []

        for geom_id in (int(c.geom1), int(c.geom2)):
            name = mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_id
            )
            names.append(name or f"geom_{geom_id}")

        result.append({
            "geoms": names,
            "penetration_mm": round(
                max(0.0, -float(c.dist) * 1000),
                4
            )
        })

    return result

for step, action in enumerate(actions):

    ctrl = np.asarray(
        act_to_mujoco(action, m),
        dtype=float
    ).reshape(-1)

    assert ctrl.shape == (m.nu,)
    assert np.isfinite(ctrl).all()

    d.ctrl[:] = ctrl

    for _ in range((7, 7, 6)[step % 3]):
        mujoco.mj_step(m, d)

    actual = float(np.rad2deg(d.qpos[lift_qid]))
    target = float(np.rad2deg(d.ctrl[lift_aid]))

    if step + 1 in (60, 62, 64, 75, 89, 90, 93, 106):
        print("\n===== CONSTRAINT DETAIL STEP", step + 1, "=====")
        print("LIFT_TARGET_DEG:", round(target, 4))
        print("LIFT_ACTUAL_DEG:", round(actual, 4))
        print("LIFT_ACTUATOR_FORCE:",
              round(float(d.actuator_force[lift_aid]), 4))
        print("LIFT_CONSTRAINT_FORCE:",
              round(float(d.qfrc_constraint[lift_vid]), 4))
        print("TOTAL_CONTACTS:", d.ncon)
        print("ACTIVE_CONSTRAINT_ROWS:", d.nefc)

        for k in range(d.ncon):
            c = d.contact[k]
            n1 = mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)
            ) or f"geom_{int(c.geom1)}"
            n2 = mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)
            ) or f"geom_{int(c.geom2)}"

            print(
                "CONTACT:",
                n1, "<->", n2,
                "DIST_MM:", round(float(c.dist) * 1000, 4),
                "EFC_ADDRESS:", int(c.efc_address)
            )

        constraint_rows = []

        for k in range(d.nefc):
            force = float(d.efc_force[k])
            if abs(force) < 0.05:
                continue

            kind = mujoco.mjtConstraint(
                int(d.efc_type[k])
            ).name

            constraint_rows.append(
                (abs(force), k, kind, int(d.efc_id[k]), force)
            )

        for _, k, kind, cid, force in sorted(
            constraint_rows, reverse=True
        )[:12]:
            print(
                "ACTIVE_CONSTRAINT:",
                "ROW:", k,
                "TYPE:", kind,
                "ID:", cid,
                "FORCE:", round(force, 4)
            )

    row = {
        "step": step + 1,
        "target_deg": target,
        "actual_deg": actual,
        "error_deg": target - actual,
        "velocity_rad_s": float(d.qvel[lift_vid]),
        "actuator_force": float(
            d.actuator_force[lift_aid]
        ),
        "joint_actuator_force": float(
            d.qfrc_actuator[lift_vid]
        ),
        "bias_force": float(
            d.qfrc_bias[lift_vid]
        ),
        "constraint_force": float(
            d.qfrc_constraint[lift_vid]
        ),
        "contacts": contact_pairs(),
    }

    records.append(row)

    if row["step"] in (
        1, 20, 40, 60, 75, 85, 89, 90,
        93, 96, 100, 105, 110
    ):
        print(
            "STEP:", row["step"],
            "TARGET:", round(target, 3),
            "ACTUAL:", round(actual, 3),
            "ERROR:", round(row["error_deg"], 3),
            "VEL:", round(row["velocity_rad_s"], 4),
            "ACT_FORCE:", round(row["actuator_force"], 4),
            "BIAS:", round(row["bias_force"], 4),
            "CONSTRAINT:",
            round(row["constraint_force"], 4),
            "CONTACTS:", len(row["contacts"])
        )

print("\n===== FINAL REPORT =====")

errors = np.array([
    abs(r["error_deg"]) for r in records
])

forces = np.array([
    r["actuator_force"] for r in records
])

velocities = np.array([
    abs(r["velocity_rad_s"]) for r in records
])

stalled = [
    r for r in records
    if abs(r["error_deg"]) > 10.0
    and abs(r["velocity_rad_s"]) < 0.02
]

contact_frames = [
    r["step"] for r in records if r["contacts"]
]

print("WORST_ERROR_DEG:", round(float(errors.max()), 4))
print("WORST_ERROR_STEP:", int(errors.argmax()) + 1)

print(
    "MAX_ABS_ACTUATOR_FORCE:",
    round(float(np.max(np.abs(forces))), 4)
)

print(
    "STALLED_STEPS_ERROR_GT10_VEL_LT0P02:",
    len(stalled)
)

print(
    "FIRST_STALLED_STEP:",
    stalled[0]["step"] if stalled else "NONE"
)

print("PENETRATION_CONTACT_STEPS:", contact_frames[:30])

print("\n===== STEP 89 DETAIL =====")

r = records[88]

for key, value in r.items():
    print(key.upper() + ":", value)

output = OUT / "lift_diagnosis_report.json"

output.write_text(
    json.dumps({
        "stage": "B386.8.89",
        "actuator_force_limited":
            int(m.actuator_forcelimited[lift_aid]),
        "actuator_force_range":
            m.actuator_forcerange[lift_aid].tolist(),
        "records": records,
        "active_scale": 0.0,
        "simulation_only": True
    }, indent=2),
    encoding="utf-8"
)

print("\nREPORT_SAVED:", output)

print("XML_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_88_COMPLETE")
