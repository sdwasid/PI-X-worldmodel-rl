import json
import math
import hashlib
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import mujoco


ROOT = Path("outputs/b386_mujoco")

SCENE_DIR = ROOT / "b386_9_84/scene_v15_shifted_wall"

SCENE = (
    SCENE_DIR /
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

ROBOT_XML = SCENE_DIR / "so101_b386_act70_v11.xml"

PREVIOUS = (
    ROOT / "b386_9_179_21/final_structural_blockers.json"
)

OUT_DIR = ROOT / "b386_9_180_1"

JSON_OUT = OUT_DIR / "geometry_correspondence_audit.json"
MD_OUT = OUT_DIR / "geometry_correspondence_audit.md"

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311fd0a3c33"
    "e78c03794eea28c797df772"
)

GEOMS = [
    "camera_box1",
    "fixed_jaw_box1",
    "moving_jaw_box1",
]

PAIRS = [
    ("camera_box1", "moving_jaw_box1"),
    ("fixed_jaw_box1", "moving_jaw_box1"),
    ("camera_box1", "fixed_jaw_box1"),
]

ANGLES_DEG = [
    0.0,
    17.499996040918493,
    40.2,
    90.0,
]

THRESHOLD_MM = 2.0


print("========== B386.9.180.1 ==========")

# ========================================================
# 1. Validate immutable inputs
# ========================================================

assert mujoco.__version__ == "3.12.0"

for path in (SCENE, ROBOT_XML, PREVIOUS):
    assert path.is_file(), f"MISSING: {path}"

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

previous = json.loads(PREVIOUS.read_text())

assert previous["scene_sha256"] == EXPECTED_HASH
assert len(previous["articulated_pairs"]) == 8

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("ROBOT_XML: FOUND")
print("PREVIOUS_BLOCKERS: PASS")


# ========================================================
# 2. Read original XML definitions
# ========================================================

root = ET.parse(ROBOT_XML).getroot()

xml_definitions = {}

for elem in root.iter("geom"):
    name = elem.get("name")

    if name in GEOMS:
        assert name not in xml_definitions
        xml_definitions[name] = dict(elem.attrib)

assert set(xml_definitions) == set(GEOMS)

print("\n========== XML DEFINITIONS ==========")

for name in GEOMS:
    print(name, xml_definitions[name])


# ========================================================
# 3. Compile MuJoCo model
# ========================================================

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

qpos0 = model.qpos0.copy()


def get_id(kind, name):
    result = mujoco.mj_name2id(
        model,
        kind,
        name
    )

    assert result >= 0, f"MISSING: {name}"

    return int(result)


def body_name(bid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            int(bid)
        )
        or f"body_{bid}"
    )


geom_ids = {
    name: get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )
    for name in GEOMS
}

gripper_jid = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper"
)

gripper_body_id = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "gripper"
)

assert int(model.jnt_type[gripper_jid]) == int(
    mujoco.mjtJoint.mjJNT_HINGE
)

gripper_address = int(
    model.jnt_qposadr[gripper_jid]
)

assert bool(model.jnt_limited[gripper_jid])

low, high = map(
    float,
    model.jnt_range[gripper_jid]
)

for angle in ANGLES_DEG:
    assert low <= math.radians(angle) <= high


# ========================================================
# 4. Recover geometric metadata
# ========================================================

geometry_metadata = {}

print("\n========== GEOMETRY METADATA ==========")

for name in GEOMS:

    gid = geom_ids[name]
    bid = int(model.geom_bodyid[gid])

    geom_type = int(model.geom_type[gid])

    assert geom_type == int(
        mujoco.mjtGeom.mjGEOM_BOX
    ), f"NOT_BOX: {name}"

    size = model.geom_size[gid].copy()

    assert np.all(np.isfinite(size))
    assert np.all(size > 0)

    info = {
        "name": name,
        "geom_id": gid,
        "body_id": bid,
        "body": body_name(bid),
        "geom_type": "BOX",
        "half_size_mm": (size * 1000).tolist(),
        "full_size_mm": (size * 2000).tolist(),
        "local_position_mm": (
            model.geom_pos[gid] * 1000
        ).tolist(),
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(
            model.geom_conaffinity[gid]
        ),
        "xml_attributes": xml_definitions[name],
    }

    geometry_metadata[name] = info

    print("\nGEOM:", name)
    print("BODY:", info["body"])
    print("HALF_SIZE_MM:", info["half_size_mm"])
    print("FULL_SIZE_MM:", info["full_size_mm"])
    print(
        "LOCAL_POSITION_MM:",
        info["local_position_mm"]
    )


# ========================================================
# 5. Calculate oriented bounding-box vertices
#
# These are the 8 corners of the compiled collision box,
# not measured vertices of the physical robot.
# ========================================================

def box_corners_world_mm(gid):

    center = np.array(
        data.geom_xpos[gid],
        dtype=float
    )

    rotation = np.array(
        data.geom_xmat[gid],
        dtype=float
    ).reshape(3, 3)

    half_size = model.geom_size[gid]

    corners = []

    for signs in itertools.product((-1, 1), repeat=3):

        local = half_size * np.array(signs)

        world = center + rotation @ local

        corners.append(
            (world * 1000).tolist()
        )

    return corners


def geom_pose(gid):

    center = np.array(
        data.geom_xpos[gid],
        dtype=float
    )

    rotation = np.array(
        data.geom_xmat[gid],
        dtype=float
    ).reshape(3, 3)

    # Relative to the common gripper frame.
    parent_center = np.array(
        data.xpos[gripper_body_id],
        dtype=float
    )

    parent_rotation = np.array(
        data.xmat[gripper_body_id],
        dtype=float
    ).reshape(3, 3)

    relative_center = (
        parent_rotation.T
        @ (center - parent_center)
    )

    relative_rotation = (
        parent_rotation.T @ rotation
    )

    return {
        "world_center_mm": (
            center * 1000
        ).tolist(),
        "gripper_frame_center_mm": (
            relative_center * 1000
        ).tolist(),
        "gripper_frame_rotation":
            relative_rotation.tolist(),
        "world_rotation": rotation.tolist(),
        "eight_corners_world_mm":
            box_corners_world_mm(gid),
    }


# ========================================================
# 6. Evaluate selected gripper configurations
#
# The five arm joints remain at model qpos0.
# Only the gripper changes.
# No mj_step or hardware control.
# ========================================================

configurations = []

print("\n========== GEOMETRY CORRESPONDENCE ==========")

for angle in ANGLES_DEG:

    data.qpos[:] = qpos0

    data.qpos[gripper_address] = math.radians(
        angle
    )

    mujoco.mj_forward(model, data)

    poses = {
        name: geom_pose(gid)
        for name, gid in geom_ids.items()
    }

    pair_results = []

    for name1, name2 in PAIRS:

        gid1 = geom_ids[name1]
        gid2 = geom_ids[name2]

        fromto = np.zeros(
            6,
            dtype=np.float64
        )

        distance_m = float(
            mujoco.mj_geomDistance(
                model,
                data,
                gid1,
                gid2,
                2.0,
                fromto
            )
        )

        assert math.isfinite(distance_m)
        assert np.all(np.isfinite(fromto))

        distance_mm = distance_m * 1000

        if 0 <= distance_m < 2.0 - 1e-12:

            segment_mm = float(
                np.linalg.norm(
                    fromto[3:] - fromto[:3]
                ) * 1000
            )

            assert abs(
                distance_mm - segment_mm
            ) < 0.02

        pair_results.append({
            "geom1": name1,
            "geom2": name2,
            "distance_mm": distance_mm,
            "below_2mm": (
                distance_mm < THRESHOLD_MM
            ),
            "penetration": (
                distance_mm < -1e-6
            ),
            "closest_point_1_world_mm":
                (fromto[:3] * 1000).tolist(),
            "closest_point_2_world_mm":
                (fromto[3:] * 1000).tolist(),
        })

    configurations.append({
        "gripper_angle_deg": angle,
        "poses": poses,
        "pair_distances": pair_results,
    })

    print(f"\nGRIPPER_ANGLE: {angle:.6f} deg")

    for p in pair_results:

        print(
            p["geom1"],
            "<->",
            p["geom2"],
            "DISTANCE_MM:",
            round(p["distance_mm"], 6),
            "BELOW_2MM:",
            p["below_2mm"]
        )


# ========================================================
# 7. Compare model-relative positions
# ========================================================

print("\n========== NOMINAL GRIPPER FRAME ==========")

nominal = configurations[1]

for name in GEOMS:

    pose = nominal["poses"][name]

    print(
        name,
        "CENTER_MM:",
        [
            round(x, 4)
            for x in pose[
                "gripper_frame_center_mm"
            ]
        ]
    )

print(
    "\nNOTE: Values are compiled collision-box coordinates;"
    " they are not physical measurements."
)


# ========================================================
# 8. Save reports
# ========================================================

report = {
    "stage": "B386.9.180.1",
    "method": "COLLISION_BOX_GEOMETRY_CORRESPONDENCE",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "robot_xml_sha256": hashlib.sha256(
        ROBOT_XML.read_bytes()
    ).hexdigest(),
    "tested_gripper_angles_deg": ANGLES_DEG,
    "geometries": geometry_metadata,
    "configurations": configurations,
    "physical_measurements_available": False,
    "model_to_physical_dimensions_verified": False,
    "structural_exception_approved": False,
    "full_self_collision_verified": False,
    "real_robot_safety_verified": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
}

JSON_OUT.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

lines = [
    "# B386.9.180.1｜碰撞盒与实物结构对应审计",
    "",
    "## 审计范围",
    "",
    "- camera_box1：摄像头安装结构的模型碰撞盒。",
    "- fixed_jaw_box1：固定夹爪模型碰撞盒。",
    "- moving_jaw_box1：活动夹爪模型碰撞盒。",
    "",
    "## 一、碰撞盒尺寸（单位：mm）",
    "",
    "| 碰撞盒 | 所属刚体 | 模型完整尺寸 |",
    "|---|---|---|",
]

for name in GEOMS:

    info = geometry_metadata[name]

    dims = " × ".join(
        f"{x:.3f}"
        for x in info["full_size_mm"]
    )

    lines.append(
        f'| {name} | {info["body"]} | {dims} |'
    )

lines += [
    "",
    "## 二、不同夹爪角度的模型几何距离",
    "",
    "| 夹爪角度 | 几何配对 | 有符号距离(mm) |",
    "|---:|---|---:|",
]

for cfg in configurations:

    for p in cfg["pair_distances"]:

        lines.append(
            f'| {cfg["gripper_angle_deg"]:.4f}° '
            f'| {p["geom1"]} ↔ {p["geom2"]} '
            f'| {p["distance_mm"]:.6f} |'
        )

lines += [
    "",
    "## 三、真实照片观察",
    "",
    "- 照片显示摄像头安装在白色腕部支架附近。",
    "- 照片显示夹爪采用固定侧和活动侧结构。",
    "- 照片未提供可用于精确尺寸换算的标尺。",
    "- 照片不能证明模型0.2 mm间隙等于实物间隙。",
    "",
    "## 四、模型与实物对应关系",
    "",
    "- 已恢复三个BOX在模型中的尺寸、局部位置与姿态。",
    "- 已恢复不同夹爪角度下的世界坐标和最近点。",
    "- 尚未取得实际零件的精确尺寸及安装公差。",
    "- 尚不能证明三个碰撞盒准确包络真实零件。",
    "",
    "## 五、当前安全结论",
    "",
    "- 环境390组连续间隙认证：PASS（此前审计）。",
    "- 夹爪局部自碰撞问题：BLOCKED。",
    "- 完整自碰撞安全：NOT VERIFIED。",
    "- 真实机器人安全：NOT VERIFIED。",
    "",
    "## 六、下一步",
    "",
    "1. 核对三个碰撞盒的实物尺寸和结构对应关系。",
    "2. 核对夹爪运动范围及设计允许间隙。",
    "3. 必要时在独立场景副本中评估建模修正。",
    "4. 不修改原始XML，不直接豁免异常配对。",
]

MD_OUT.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")

print("MODEL_GEOMETRIES_RECOVERED:", len(GEOMS))
print("GRIPPER_CONFIGURATIONS:", len(ANGLES_DEG))
print("GEOMETRY_PAIR_COMPARISONS:", len(PAIRS) * len(ANGLES_DEG))
print("BOX_CORNER_SETS: RECOVERED")
print("MODEL_GEOMETRY_AUDIT: COMPLETE")

print("PHYSICAL_DIMENSIONS_VERIFIED: NO")
print("MODEL_PHYSICAL_CORRESPONDENCE: NOT_VERIFIED")
print("STRUCTURAL_EXCEPTION_APPROVED: NO")

print("FULL_SELF_COLLISION_VERIFIED: NO")
print("REAL_ROBOT_SAFETY_VERIFIED: NO")

print("\n========== SAFETY ==========")

print("ORIGINAL_XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("\nJSON_REPORT:", JSON_OUT)
print("MD_REPORT:", MD_OUT)

print("\nB386_9_180_1_COMPLETE")
