import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_34_corner_clearance"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P32 = ROOT / (
    "b392_mujoco/b392_32_translation_ik/"
    "B392_32_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p32 = json.loads(P32.read_text())

assert p32["summary"]["ik_acceptable"]
assert p32["summary"]["path_clear"]

q = np.asarray(
    p32["summary"]["candidate_q_deg"],
    dtype=float
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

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
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joint_names
]

assert all(x >= 0 for x in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

rec = source["records"][45]

xyz = np.asarray(rec["object_xyz"], float)
quat = np.asarray(rec["object_quaternion"], float)
quat /= np.linalg.norm(quat)

for n in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, n
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

gid53 = 53

assert int(m.geom_bodyid[gid53]) == mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY,
    "moving_jaw_so101_v1"
)

def forward(angle):
    qq = q.copy()
    qq[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def local_geom_center(gid):
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    return (
        R.T @ (d.geom_xpos[gid] - center)
    ) * 1000

def robot_object_contacts():
    contacts = []

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        # Explicitly exclude table/background contacts.
        if other == og:
            continue

        bid = int(m.geom_bodyid[other])

        if bid == 0:
            continue

        name = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_GEOM, other
            ) or f"UNNAMED_GEOM_{other}"
        )

        body = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, bid
            ) or f"BODY_{bid}"
        )

        center = d.geom_xpos[og].copy()
        R = d.geom_xmat[og].reshape(3, 3).copy()

        pos_local = (
            R.T @ (np.asarray(c.pos) - center)
        ) * 1000

        contacts.append({
            "geom_id": other,
            "geom_name": name,
            "body_name": body,
            "distance_mm": float(c.dist * 1000),
            "position_local_mm": pos_local.tolist()
        })

    return contacts

results = []

print("=" * 72)
print("B392.34 MOVING JAW CORNER CLEARANCE")
print("=" * 72)

print("GEOM53_BODY: moving_jaw_so101_v1")
print("OBJECT_TOP_LOCAL_Z_MM: 52.5")
print("CANDIDATE_Q_DEG:", q.tolist())

for angle in (45, 44, 43, 42.5, 42.2, 42.1, 42, 41.5, 41):

    forward(angle)

    geom53_center = local_geom_center(gid53)

    # Oriented-box corner positions in object frame.
    half = m.geom_size[gid53].copy()

    R53 = d.geom_xmat[gid53].reshape(3, 3)
    center53 = d.geom_xpos[gid53].copy()

    object_center = d.geom_xpos[og].copy()
    object_R = d.geom_xmat[og].reshape(3, 3)

    corners = []

    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):

                local_corner = np.array([
                    sx * half[0],
                    sy * half[1],
                    sz * half[2]
                ])

                world_corner = (
                    center53 + R53 @ local_corner
                )

                object_local = (
                    object_R.T
                    @ (world_corner - object_center)
                ) * 1000

                corners.append(object_local)

    corners = np.asarray(corners)

    min_z = float(corners[:, 2].min())
    max_z = float(corners[:, 2].max())

    contacts = robot_object_contacts()

    geom53_contacts = [
        c for c in contacts
        if c["geom_id"] == gid53
    ]

    entry = {
        "angle_deg": angle,
        "geom53_center_local_mm":
            geom53_center.tolist(),
        "geom53_min_z_mm": min_z,
        "geom53_max_z_mm": max_z,
        "geom53_min_z_minus_object_top_mm":
            min_z - 52.5,
        "geom53_contacts": geom53_contacts,
        "robot_object_contacts": contacts
    }

    results.append(entry)

    print(
        f"ANGLE={angle:4.1f}",
        f"GEOM53_MIN_Z={min_z:.3f}mm",
        f"TOP_DELTA={min_z-52.5:.3f}mm",
        f"GEOM53_CONTACTS={len(geom53_contacts)}"
    )

    for c in geom53_contacts:
        print(
            "  CONTACT:",
            f"DIST={c['distance_mm']:.4f}mm",
            "LOCAL_POS=",
            np.round(
                c["position_local_mm"], 3
            ).tolist()
        )

result = {
    "stage": "B392.34",
    "geom53_id": gid53,
    "geom53_body": "moving_jaw_so101_v1",
    "object_top_local_z_mm": 52.5,
    "results": results,
    "robot_object_contacts_only": True,
    "height_adjustment_ik_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

output = OUT / "B392_34_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("POSES_CHECKED:", len(results))
print(
    "GEOM53_CONTACT_POSES:",
    sum(
        bool(r["geom53_contacts"])
        for r in results
    )
)
print(
    "FIRST_GEOM53_CONTACT_ANGLE:",
    next(
        (
            r["angle_deg"]
            for r in results
            if r["geom53_contacts"]
        ),
        None
    )
)
print("HEIGHT_ADJUSTMENT_IK_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.34 COMPLETE")
