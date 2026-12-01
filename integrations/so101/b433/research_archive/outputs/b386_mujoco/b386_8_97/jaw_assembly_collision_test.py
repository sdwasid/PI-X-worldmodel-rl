import os
import sys
import json
from pathlib import Path
from collections import defaultdict

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_97"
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

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(table["episode_index"].to_numpy(), dtype=int)
frames = np.asarray(table["frame_index"].to_numpy(), dtype=int)

idx = np.flatnonzero(eps == 27)
idx = idx[np.argsort(frames[idx])]

assert len(idx) >= 110

state = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float,
)

actions = np.asarray(
    [
        table["action"][int(i)].as_py()
        for i in idx[:110]
    ],
    dtype=float,
)

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def run_case(label, disable_42):
    m = mujoco.MjModel.from_xml_path(str(SCENE))

    def mid(kind, name):
        i = mujoco.mj_name2id(m, kind, name)
        assert i >= 0, name
        return int(i)

    base = mid(mujoco.mjtObj.mjOBJ_BODY, "base")
    table_gid = mid(mujoco.mjtObj.mjOBJ_GEOM, "b386_table")

    jids = [
        mid(mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in NAMES
    ]
    aids = [
        mid(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in NAMES
    ]
    qids = [
        int(m.jnt_qposadr[j])
        for j in jids
    ]

    def is_robot(body):
        body = int(body)
        while body > 0:
            if body == base:
                return True
            body = int(m.body_parentid[body])
        return False

    if disable_42:

        jaw_names = [
            "gripper",
            "moving_jaw_so101_v1",
        ]

        jaw_bodies = {
            mid(mujoco.mjtObj.mjOBJ_BODY, n)
            for n in jaw_names
        }

        disabled = []

        for gid in range(m.ngeom):

            if int(m.geom_bodyid[gid]) in jaw_bodies:
                m.geom_contype[gid] = 0
                m.geom_conaffinity[gid] = 0
                disabled.append(gid)

        assert all(x in disabled for x in (42, 43, 53, 58))

        print("DISABLED_JAW_GEOMS:", disabled)

    d = mujoco.MjData(m)

    q0 = np.zeros(6)
    q0[:5] = np.deg2rad(state[:5])

    lo, hi = m.actuator_ctrlrange[aids[5]]
    q0[5] = lo + np.clip(state[5], 0, 100) / 100 * (hi - lo)

    mujoco.mj_resetData(m, d)
    d.qpos[qids] = q0
    d.qvel[:] = 0
    d.ctrl[aids] = q0

    mujoco.mj_forward(m, d)

    for _ in range(100):
        mujoco.mj_step(m, d)

    stats = defaultdict(
        lambda: {
            "physics_contacts": 0,
            "action_steps": set(),
            "max_penetration_mm": 0.0,
            "first_action_step": None,
            "body": "",
        }
    )

    step89_details = []
    worst_lift_error = 0.0
    step89_error = None

    for step, action in enumerate(actions, start=1):
        ctrl = np.asarray(
            act_to_mujoco(action, m),
            dtype=float,
        ).reshape(-1)

        assert ctrl.shape == (m.nu,)
        assert np.isfinite(ctrl).all()
        d.ctrl[:] = ctrl

        for _ in range((7, 7, 6)[(step - 1) % 3]):
            mujoco.mj_step(m, d)

            for k in range(d.ncon):
                c = d.contact[k]
                g1, g2 = int(c.geom1), int(c.geom2)

                if g1 == table_gid:
                    other = g2
                elif g2 == table_gid:
                    other = g1
                else:
                    continue

                if not is_robot(m.geom_bodyid[other]):
                    continue

                if float(c.dist) > 0.0005:
                    continue

                geom_name = (
                    mujoco.mj_id2name(
                        m, mujoco.mjtObj.mjOBJ_GEOM, other
                    ) or f"geom_{other}"
                )

                body_name = (
                    mujoco.mj_id2name(
                        m,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(m.geom_bodyid[other])
                    ) or "unnamed"
                )

                penetration = max(0.0, -float(c.dist) * 1000)

                s = stats[other]
                s["body"] = body_name
                s["physics_contacts"] += 1
                s["action_steps"].add(step)
                s["max_penetration_mm"] = max(
                    s["max_penetration_mm"], penetration
                )

                if s["first_action_step"] is None:
                    s["first_action_step"] = step

                if step == 89 and len(step89_details) < 20:
                    step89_details.append({
                        "geom_id": other,
                        "geom_name": geom_name,
                        "body": body_name,
                        "penetration_mm": round(penetration, 4),
                    })

        lift_error = abs(
            np.rad2deg(
                d.qpos[qids[1]] - d.ctrl[aids[1]]
            )
        )

        worst_lift_error = max(worst_lift_error, lift_error)

        if step == 89:
            step89_error = float(lift_error)

    results = []

    for gid, s in stats.items():
        results.append({
            "geom_id": gid,
            "geom_name": (
                mujoco.mj_id2name(
                    m, mujoco.mjtObj.mjOBJ_GEOM, gid
                ) or f"geom_{gid}"
            ),
            "body": s["body"],
            "physics_contacts": s["physics_contacts"],
            "action_steps_count": len(s["action_steps"]),
            "max_penetration_mm": round(
                s["max_penetration_mm"], 4
            ),
            "first_action_step": s["first_action_step"],
        })

    results.sort(
        key=lambda x: (
            -x["action_steps_count"],
            -x["max_penetration_mm"]
        )
    )

    print(f"\n===== {label} =====")
    print("STEP89_LIFT_ERROR_DEG:", round(step89_error, 4))
    print("MAX_LIFT_ERROR_DEG:", round(worst_lift_error, 4))
    print("TABLE_CONTACT_GEOM_COUNT:", len(results))

    for x in results:
        print(
            "GEOM_ID:", x["geom_id"],
            "NAME:", x["geom_name"],
            "BODY:", x["body"],
            "CONTACT_ACTION_STEPS:", x["action_steps_count"],
            "MAX_PENETRATION_MM:", x["max_penetration_mm"],
            "FIRST_STEP:", x["first_action_step"],
        )

    print("STEP89_TABLE_CONTACTS:", step89_details)

    return {
        "step89_lift_error_deg": step89_error,
        "max_lift_error_deg": worst_lift_error,
        "table_contacts": results,
        "step89_table_contacts": step89_details,
    }

print("========== B386.8.94 TABLE COLLISION DIAGNOSIS ==========")

original = run_case("ORIGINAL", False)
disabled = run_case("BOTH_JAWS_DISABLED", True)

print("\n===== FINAL REPORT =====")

print(
    "ORIGINAL_STEP89_ERROR_DEG:",
    round(original["step89_lift_error_deg"], 4)
)

print(
    "GEOM42_DISABLED_STEP89_ERROR_DEG:",
    round(disabled["step89_lift_error_deg"], 4)
)

print(
    "ORIGINAL_TABLE_CONTACT_GEOMS:",
    [x["geom_id"] for x in original["table_contacts"]]
)

print(
    "AFTER_DISABLE42_TABLE_CONTACT_GEOMS:",
    [x["geom_id"] for x in disabled["table_contacts"]]
)

print(
    "REMAINING_TABLE_CONTACT_COUNT:",
    len(disabled["table_contacts"])
)

print("FORCE_LIMIT_MODIFIED: NO")
print("SCENE_XML_MODIFIED: NO")
print("REAL_HARDWARE_CONNECTION: NO")
print("ACTIVE_SCALE: 0.0")

report = OUT / "jaw_assembly_diagnosis.json"

report.write_text(
    json.dumps(
        {
            "stage": "B386.8.94",
            "original": original,
            "both_jaws_disabled": disabled,
            "simulation_only": True,
            "active_scale": 0.0,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("REPORT_SAVED:", report)
print("\nB386_8_94_COMPLETE")
