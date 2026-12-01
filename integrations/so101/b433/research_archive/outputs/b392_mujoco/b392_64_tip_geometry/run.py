import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_64_tip_geometry"
OUT.mkdir(parents=True, exist_ok=True)

scene = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

source = json.loads((
    ROOT /
    "b391_mujoco/b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

p62 = json.loads((
    ROOT /
    "b392_mujoco/b392_62_opposing_contact/"
    "B392_62_RESULTS.json"
).read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in jnames
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])

assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE

oq = int(m.jnt_qposadr[oj])

half = np.array([30.0, 17.5, 52.5])

tip_names = [
    f"{side}_jaw_sph_tip{i}"
    for side in ("fixed", "moving")
    for i in (1, 2, 3)
]

tip_ids = []

for n in tip_names:
    g = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        n
    )
    assert g >= 0, n
    tip_ids.append(g)

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def local_position(g):
    return R.T @ (
        d.geom_xpos[g] - xyz
    ) * 1000

results = []

print("=" * 72)
print("B392.64 TIP GEOMETRY AUDIT")
print("=" * 72)

for dy in [-2, 0]:

    matches = [
        r for r in p62["results"]
        if r.get("dy_mm") == dy
        and "q_open_deg" in r
    ]

    assert len(matches) == 1

    qbase = np.asarray(
        matches[0]["q_open_deg"],
        dtype=float
    )

    print(f"\n========== DY={dy:+} mm ==========")

    for angle in [45, 22, 20, 19, 17]:

        q = qbase.copy()
        q[5] = float(angle)

        forward(q)

        print(f"\nANGLE={angle}")

        for n, g in zip(tip_names, tip_ids):

            pos = local_position(g)

            radius = float(m.geom_size[g, 0]) * 1000

            # Sphere projection overlaps the nominal box
            # in X and Z, including the sphere radius.
            x_overlap = (
                abs(pos[0]) <= half[0] + radius
            )

            z_overlap = (
                abs(pos[2]) <= half[2] + radius
            )

            # Signed distance from the sphere surface
            # to each nominal Y face.
            #
            # Negative means overlap with that Y plane,
            # not necessarily a 3D collision.
            gap_y_minus = (
                -half[1] - pos[1] - radius
            )

            gap_y_plus = (
                pos[1] - half[1] - radius
            )

            if pos[1] < 0:
                expected_face = "Y-"
                nominal_gap = gap_y_minus
            else:
                expected_face = "Y+"
                nominal_gap = gap_y_plus

            row = {
                "dy_mm": dy,
                "angle_deg": angle,
                "tip": n,
                "local_xyz_mm": pos.tolist(),
                "radius_mm": radius,
                "x_overlap": bool(x_overlap),
                "z_overlap": bool(z_overlap),
                "expected_face": expected_face,
                "nominal_gap_mm": float(nominal_gap)
            }

            results.append(row)

            print(
                n,
                "XYZ=",
                np.round(pos, 3).tolist(),
                "FACE=", expected_face,
                "GAP_MM=",
                round(nominal_gap, 3),
                "X_OVERLAP=", x_overlap,
                "Z_OVERLAP=", z_overlap
            )

output = OUT / "B392_64_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.64",
        "results": results,
        "nominal_box_diagnostic_only": True,
        "exact_mesh_distance_verified": False,
        "static_only": True,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")
print("TIP_RECORDS:", len(results))
print("NOMINAL_BOX_DIAGNOSTIC_ONLY: True")
print("EXACT_MESH_DISTANCE_VERIFIED: False")
print("STATIC_ONLY: True")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.64 COMPLETE")
