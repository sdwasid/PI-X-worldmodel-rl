import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = Path(
    "outputs/b391_mujoco/"
    "b391_53_height_scan/"
    "B391_53_RESULTS.json"
)

OUT = Path(
    "outputs/b391_mujoco/"
    "b391_56_collision_ablation"
)
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

def gid(name):
    if name.startswith("geom_"):
        idx = int(name.split("_")[1])
        assert geom_name(idx) == name
        return idx

    idx = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )

    assert idx >= 0, name
    return int(idx)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = gid("b386_object_geom")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

candidates = [
    r for r in previous
    if r["frame"] == 116
    and r["height_mm"] == 10
]

assert candidates

best = min(
    candidates,
    key=lambda r: (
        r["fixed_error_mm"]
        + r["moving_error_mm"]
        + 10 * max(
            0,
            -r["worst_nonpad_mm"] - 0.25
        )
    )
)

record = source["records"][115]

q = np.deg2rad(
    np.asarray(best["q_deg"], dtype=float)
)

d.qpos[:] = m.qpos0
d.qpos[qids] = q
d.qpos[oq:oq+3] = record["object_xyz"]

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)
quat /= np.linalg.norm(quat)

d.qpos[oq+3:oq+7] = quat
d.qvel[:] = 0

tip_names = [
    f"{side}_jaw_sph_tip{i}"
    for side in ("fixed", "moving")
    for i in (1, 2, 3)
]

mesh_names = ["geom_42", "geom_53"]

moving_box = ["moving_jaw_box1"]

fixed_boxes = [
    "fixed_jaw_box3",
    "fixed_jaw_box4"
]

cases = {
    "BASELINE": [],
    "A_NO_TIPS": tip_names,
    "B_NO_MESH": mesh_names,
    "C_NO_MOVING_BOX1": moving_box,
    "D_NO_FIXED_BOX34": fixed_boxes,
    "E_NO_TIPS_MESH": tip_names + mesh_names,
    "F_COMBINED": (
        tip_names
        + mesh_names
        + moving_box
        + fixed_boxes
    )
}

original_contype = m.geom_contype.copy()
original_affinity = m.geom_conaffinity.copy()

results = []

print("=" * 78)
print("B391.56 COLLISION PROXY ABLATION")
print("=" * 78)

print("FRAME=116")
print("HEIGHT=10mm")
print("SEED:", best["seed_id"])
print("Q_DEG:", np.round(best["q_deg"], 4).tolist())

for case_name, disabled in cases.items():

    m.geom_contype[:] = original_contype
    m.geom_conaffinity[:] = original_affinity

    for name in disabled:
        idx = gid(name)
        m.geom_contype[idx] = 0
        m.geom_conaffinity[idx] = 0

    mujoco.mj_forward(m, d)

    contacts = []

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        name = geom_name(other)

        if name == "b386_table":
            continue

        contacts.append({
            "geom": name,
            "distance_mm": float(c.dist) * 1000
        })

    contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    worst = (
        contacts[0]["distance_mm"]
        if contacts else 0.0
    )

    entry = {
        "case": case_name,
        "disabled": disabled,
        "worst_mm": worst,
        "contacts": contacts[:10]
    }

    results.append(entry)

    print(f"\nCASE={case_name}")
    print("WORST_MM:", round(worst, 4))

    for c in contacts[:6]:
        print(
            " ",
            c["geom"],
            round(c["distance_mm"], 4)
        )

m.geom_contype[:] = original_contype
m.geom_conaffinity[:] = original_affinity

output = OUT / "B391_56_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.56",
        "results": results,
        "diagnostic_only": True,
        "collision_disabling_is_not_success": True,
        "source_modified": False,
        "xml_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("CASES:", len(results))
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.56 COMPLETE")
