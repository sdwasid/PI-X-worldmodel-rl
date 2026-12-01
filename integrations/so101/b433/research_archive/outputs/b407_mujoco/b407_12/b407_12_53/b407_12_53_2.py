from pathlib import Path
from copy import deepcopy
import hashlib
import json
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SRC = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53"
)

OUT.mkdir(parents=True, exist_ok=True)

DST = SRC.parent / "scene_b407_12_53_2_bin2_left_candidate.xml"

REPORT = OUT / "B407_12_53_2_REPORT.json"

assert SRC.is_file(), "SOURCE_SCENE_MISSING"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

source_hash_before = sha256(SRC)

# --------------------------------------------------
# 1. 生成独立 XML 候选
# --------------------------------------------------

tree = ET.parse(SRC)
root = tree.getroot()

matches = [
    e for e in root.iter("geom")
    if e.get("name") == "b386_visual_bin2_left"
]

assert len(matches) == 1, (
    f"BIN2_LEFT_COUNT_INVALID:{len(matches)}"
)

geom = matches[0]

original_pos = np.fromstring(
    geom.get("pos"),
    sep=" "
)

assert original_pos.size == 3

original_x = float(original_pos[0])

# 从实际 MuJoCo 模型读取底板世界边界
base_model = mujoco.MjModel.from_xml_path(str(SRC))
base_data = mujoco.MjData(base_model)

mujoco.mj_forward(base_model, base_data)

floor_gid = mujoco.mj_name2id(
    base_model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_visual_bin2_floor"
)

left_gid = mujoco.mj_name2id(
    base_model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_visual_bin2_left"
)

assert floor_gid >= 0
assert left_gid >= 0

floor_center = base_data.geom_xpos[floor_gid]
floor_halfsize = base_model.geom_size[floor_gid]

floor_left_edge = float(
    floor_center[0] - floor_halfsize[0]
)

# 原始挡板是 world 下的 geom，确保局部坐标等于世界坐标
assert int(base_model.geom_bodyid[left_gid]) == 0

assert abs(
    original_x -
    base_data.geom_xpos[left_gid][0]
) < 1e-8

candidate_pos = original_pos.copy()
candidate_pos[0] = floor_left_edge

geom.set(
    "pos",
    " ".join(
        f"{x:.9f}" for x in candidate_pos
    )
)

# 保留原始 XML，写入独立候选
tree.write(
    DST,
    encoding="unicode",
    xml_declaration=True
)

assert sha256(SRC) == source_hash_before, (
    "SOURCE_XML_MODIFIED"
)

# --------------------------------------------------
# 2. 场景加载与静态状态设置
# --------------------------------------------------

STATE = [
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994,
]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def load_scene(path):

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)

    for name, value in zip(JOINTS, STATE):

        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name
        )

        assert jid >= 0, f"JOINT_MISSING:{name}"

        addr = int(model.jnt_qposadr[jid])

        data.qpos[addr] = (
            0.7894891866084001
            if name == "gripper"
            else np.deg2rad(value)
        )

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint"
    )

    assert jid >= 0

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr:addr+7] = [
        0.2728,
        0.1656,
        0.053,
        1, 0, 0, 0
    ]

    mujoco.mj_forward(model, data)

    return model, data

def geom_info(model, data, name):

    gid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )

    assert gid >= 0, name

    return {
        "id": int(gid),
        "xyz": data.geom_xpos[gid].tolist(),
        "size": model.geom_size[gid].tolist(),
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(model.geom_conaffinity[gid]),
    }

def bbox_from_mask(mask):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()),
        int(ys.max())
    ]

def render_camera(model, data, camera):

    gid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom"
    )

    assert gid >= 0

    with mujoco.Renderer(
        model,
        width=640,
        height=480
    ) as renderer:

        renderer.update_scene(
            data,
            camera=camera
        )

        rgb = np.asarray(
            renderer.render()
        ).copy()

        renderer.enable_segmentation_rendering()

        try:
            renderer.update_scene(
                data,
                camera=camera
            )

            seg = np.asarray(
                renderer.render()
            ).copy()

        finally:
            renderer.disable_segmentation_rendering()

    mask = seg[:, :, 0] == gid

    return (
        rgb,
        bbox_from_mask(mask),
        int(mask.sum())
    )

# --------------------------------------------------
# 3. 基线与候选分别检查
# --------------------------------------------------

report = {
    "stage": "B407.12.53.2",
    "source_scene": str(SRC),
    "candidate_scene": str(DST),
    "source_sha256_before": source_hash_before,
    "original_bin2_left_x": original_x,
    "candidate_bin2_left_x": floor_left_edge,
    "shift_m": floor_left_edge - original_x,
    "scenes": {},
}

for label, path in [
    ("baseline", SRC),
    ("candidate", DST)
]:

    model, data = load_scene(path)

    scene = {
        "initial_contacts": int(data.ncon),
        "geometries": {},
        "cameras": {},
    }

    for name in [
        "b386_object_geom",
        "b386_visual_bin2_floor",
        "b386_visual_bin2_left",
        "b386_visual_bin2_right",
        "b386_visual_bin2_near",
        "b386_visual_bin2_far",
    ]:

        scene["geometries"][name] = geom_info(
            model,
            data,
            name
        )

    for camera in [
        "front_cam",
        "wrist_cam"
    ]:

        rgb, bbox, pixels = render_camera(
            model,
            data,
            camera
        )

        scene["cameras"][camera] = {
            "bbox": bbox,
            "visible_pixels": pixels,
        }

        image_path = OUT / (
            f"B407_12_53_2_{label}_{camera}.png"
        )

        assert cv2.imwrite(
            str(image_path),
            cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )
        )

    report["scenes"][label] = scene

# --------------------------------------------------
# 4. 验证候选只改变指定挡板位置
# --------------------------------------------------

m0, d0 = load_scene(SRC)
m1, d1 = load_scene(DST)

assert m0.ngeom == m1.ngeom
assert m0.nbody == m1.nbody
assert m0.ncam == m1.ncam

target_name = "b386_visual_bin2_left"

changed = []

for gid in range(m0.ngeom):

    name0 = mujoco.mj_id2name(
        m0,
        mujoco.mjtObj.mjOBJ_GEOM,
        gid
    )

    name1 = mujoco.mj_id2name(
        m1,
        mujoco.mjtObj.mjOBJ_GEOM,
        gid
    )

    assert name0 == name1

    if not np.allclose(
        m0.geom_pos[gid],
        m1.geom_pos[gid],
        atol=1e-10,
        rtol=0
    ):
        changed.append(name0)

assert changed == [target_name], (
    f"UNEXPECTED_GEOM_CHANGES:{changed}"
)

assert sha256(SRC) == source_hash_before

report["changed_geom_positions"] = changed
report["source_sha256_after"] = sha256(SRC)
report["candidate_sha256"] = sha256(DST)

REPORT.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# --------------------------------------------------
# 5. 最终输出
# --------------------------------------------------

print("========== B407.12.53.2 FINAL ==========")

print("SOURCE_XML_UNCHANGED:", True)
print("CANDIDATE_CREATED:", DST.is_file())

print("ORIGINAL_LEFT_X:", original_x)
print("CANDIDATE_LEFT_X:", floor_left_edge)
print(
    "SHIFT_MM:",
    round((floor_left_edge-original_x)*1000, 3)
)

print("CHANGED_GEOMS:", changed)

for label in ["baseline", "candidate"]:

    s = report["scenes"][label]

    print(
        label.upper(),
        "INITIAL_CONTACTS:",
        s["initial_contacts"]
    )

    for camera in ["front_cam", "wrist_cam"]:

        c = s["cameras"][camera]

        print(
            label.upper(),
            camera,
            "BBOX:",
            c["bbox"],
            "VISIBLE_PIXELS:",
            c["visible_pixels"]
        )

print("REPORT:", REPORT)
print("SOURCE_XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.2 COMPLETE ==========")
