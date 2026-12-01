import os
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SRC = ROOT / (
    "outputs/b396_mujoco/b396_51_rigid_motion/"
    "B396_51_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_52_motion_analysis/"
    "B396_52_RESULTS.json"
)

assert SRC.is_file()

data = json.loads(SRC.read_text(encoding="utf-8"))

assert data["model_hash_verified"] is True
assert len(data["results"]) == 2

results = []

print("========== B396.52 MOTION ANALYSIS ==========")

for episode in data["results"]:

    s = episode["summary"]
    records = episode["records"]

    assert len(records) == 200

    relative_pos = np.asarray(
        [r["relative_pos"] for r in records],
        dtype=float,
    )

    relative_rot = np.asarray(
        [r["relative_rot"] for r in records],
        dtype=float,
    )

    assert relative_pos.shape == (200, 3)
    assert relative_rot.shape == (200, 3, 3)

    R0 = relative_rot[0]
    R1 = relative_rot[-1]

    # 在保持起始物体坐标系中表示最终相对旋转。
    delta_R = R0.T @ R1

    rotvec = Rotation.from_matrix(
        delta_R
    ).as_rotvec()

    angle_rad = float(np.linalg.norm(rotvec))

    if angle_rad > 1e-12:
        axis = rotvec / angle_rad
    else:
        axis = np.zeros(3)

    translation_mm = (
        relative_pos[-1] - relative_pos[0]
    ) * 1000.0

    # 固定参考点：保持起始时物体局部坐标系中的点。
    # 使用初始接触点均值作为参考点。
    initial_contacts = records[0]["contact_points"]

    assert len(initial_contacts) > 0

    initial_local_points = np.asarray(
        [
            p["object_local_pos"]
            for p in initial_contacts
        ],
        dtype=float,
    )

    reference_local = initial_local_points.mean(axis=0)

    # 该固定物体参考点在夹爪坐标系中的运动。
    p0 = relative_pos[0] + R0 @ reference_local
    p1 = relative_pos[-1] + R1 @ reference_local

    point_total_mm = (p1 - p0) * 1000.0

    # 同一固定参考点的旋转贡献。
    point_rotation_mm = (
        (R1 - R0) @ reference_local
    ) * 1000.0

    assert np.allclose(
        point_total_mm,
        translation_mm + point_rotation_mm,
        atol=1e-7,
    )

    # 按接触侧与几何体追踪接触点。
    # 同一几何体可能存在多个接触点，因此采用质心统计，
    # 不将质心移动直接解释为单个物理接触点滑动。
    contact_tracks = defaultdict(list)

    for record in records:

        grouped = defaultdict(list)

        for point in record["contact_points"]:

            key = (
                point["side"],
                point["geom"],
            )

            grouped[key].append(
                np.asarray(
                    point["object_local_pos"],
                    dtype=float,
                )
            )

        for key, points in grouped.items():

            centroid = np.mean(points, axis=0)

            contact_tracks[key].append({
                "step": record["step"],
                "centroid": centroid.tolist(),
                "count": len(points),
            })

    contact_summary = []

    for key, track in sorted(contact_tracks.items()):

        positions = np.asarray(
            [t["centroid"] for t in track],
            dtype=float,
        )

        displacement_mm = (
            positions[-1] - positions[0]
        ) * 1000.0

        path_length_mm = float(
            np.linalg.norm(
                np.diff(positions, axis=0),
                axis=1,
            ).sum() * 1000.0
        ) if len(positions) > 1 else 0.0

        item = {
            "side": key[0],
            "geom": key[1],
            "observed_frames": len(track),
            "first_step": track[0]["step"],
            "last_step": track[-1]["step"],
            "centroid_delta_mm": displacement_mm.tolist(),
            "centroid_path_length_mm": path_length_mm,
        }

        contact_summary.append(item)

    print()
    print(f"========== X={s['x_mm']:+.2f}mm ==========")

    print(
        "TRANSLATION_MM:",
        np.round(translation_mm, 6).tolist(),
    )

    print(
        "ROTATION_DEG:",
        round(float(np.rad2deg(angle_rad)), 6),
    )

    print(
        "ROTATION_AXIS_OBJECT_INITIAL:",
        np.round(axis, 6).tolist(),
    )

    print(
        "REFERENCE_POINT_LOCAL_M:",
        np.round(reference_local, 8).tolist(),
    )

    print(
        "REFERENCE_POINT_TOTAL_MM:",
        np.round(point_total_mm, 6).tolist(),
    )

    print(
        "REFERENCE_POINT_ROTATION_MM:",
        np.round(point_rotation_mm, 6).tolist(),
    )

    print(
        "REFERENCE_POINT_TRANSLATION_MM:",
        np.round(translation_mm, 6).tolist(),
    )

    print(
        "CONTACT_GEOMETRIES:",
        len(contact_summary),
    )

    for item in contact_summary:

        print(
            f"  SIDE={item['side']} "
            f"GEOM={item['geom']} "
            f"FRAMES={item['observed_frames']} "
            f"CENTROID_DELTA_MM="
            f"{np.round(item['centroid_delta_mm'],6).tolist()} "
            f"PATH_MM={item['centroid_path_length_mm']:.6f}"
        )

    results.append({
        "x_mm": s["x_mm"],
        "translation_mm": translation_mm.tolist(),
        "rotation_deg": float(np.rad2deg(angle_rad)),
        "rotation_axis_object_initial": axis.tolist(),
        "reference_point_local_m": reference_local.tolist(),
        "reference_point_total_mm": point_total_mm.tolist(),
        "reference_point_rotation_mm": point_rotation_mm.tolist(),
        "contact_geometries": contact_summary,
    })

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.52",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.52 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.52 MOTION ANALYSIS COMPLETE")
