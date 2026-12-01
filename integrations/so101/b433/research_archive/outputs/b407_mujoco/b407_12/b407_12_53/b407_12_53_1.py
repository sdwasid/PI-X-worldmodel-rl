from pathlib import Path
import json
import hashlib
import numpy as np
import mujoco

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

REPORT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_52/"
    "B407_12_52_REPORT.json"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_1_REPORT.json"
)

assert SCENE.is_file(), "SCENE_MISSING"
assert REPORT.is_file(), "B407_12_52_REPORT_MISSING"

sha_before = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

state = [
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994,
]

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

for name, value in zip(joints, state):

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

def obj_name(objtype, idx):
    return mujoco.mj_id2name(
        model,
        objtype,
        idx
    )

def vec(x):
    return np.asarray(x, dtype=float).tolist()

def body_chain(bid):
    chain = []
    seen = set()

    while bid >= 0 and bid not in seen:
        seen.add(bid)

        chain.append({
            "id": int(bid),
            "name": obj_name(
                mujoco.mjtObj.mjOBJ_BODY,
                bid
            ),
        })

        if bid == 0:
            break

        bid = int(model.body_parentid[bid])

    return chain

result = {
    "stage": "B407.12.53.1",
    "scene": str(SCENE),
    "scene_sha256": sha_before,
    "target": {},
    "cameras": {},
    "scene_geometries": [],
    "scene_bodies": [],
    "visual_markers": [],
}

print("========== B407.12.53.1 START ==========")
print("SCENE_SHA256:", sha_before)

# -------------------------------------------------
# 1. 目标几何体
# -------------------------------------------------

gid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert gid >= 0, "TARGET_GEOM_MISSING"

bid = int(model.geom_bodyid[gid])

target = {
    "geom_id": int(gid),
    "geom_name": "b386_object_geom",
    "body_name": obj_name(
        mujoco.mjtObj.mjOBJ_BODY,
        bid
    ),
    "geom_type": int(model.geom_type[gid]),
    "geom_size": vec(model.geom_size[gid]),
    "world_xyz": vec(data.geom_xpos[gid]),
    "rgba": vec(model.geom_rgba[gid]),
    "contype": int(model.geom_contype[gid]),
    "conaffinity": int(model.geom_conaffinity[gid]),
    "body_chain": body_chain(bid),
}

if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
    target["box_dimensions_m"] = vec(
        2 * model.geom_size[gid, :3]
    )

result["target"] = target

print("\n===== TARGET OBJECT =====")

for k, v in target.items():
    print(k.upper(), ":", v)

# -------------------------------------------------
# 2. 双相机安装结构
# -------------------------------------------------

print("\n===== CAMERA INSTALLATION =====")

for name in ("front_cam", "wrist_cam"):

    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        name
    )

    assert cid >= 0, f"CAMERA_MISSING:{name}"

    bid = int(model.cam_bodyid[cid])

    camera = {
        "camera_id": int(cid),
        "parent_body": obj_name(
            mujoco.mjtObj.mjOBJ_BODY,
            bid
        ),
        "parent_body_id": bid,
        "body_chain": body_chain(bid),
        "local_xyz": vec(model.cam_pos[cid]),
        "local_quat_wxyz": vec(model.cam_quat[cid]),
        "world_xyz": vec(data.cam_xpos[cid]),
        "world_rotation_matrix": vec(
            data.cam_xmat[cid].reshape(3,3)
        ),
        "fovy_deg": float(model.cam_fovy[cid]),
    }

    result["cameras"][name] = camera

    print("\nCAMERA:", name)

    for k, v in camera.items():
        print(k.upper(), ":", v)

# -------------------------------------------------
# 3. 所有物体及其世界坐标
# -------------------------------------------------

print("\n===== SCENE BODIES =====")

for bid in range(model.nbody):

    name = obj_name(
        mujoco.mjtObj.mjOBJ_BODY,
        bid
    )

    body = {
        "id": bid,
        "name": name,
        "parent_id": int(model.body_parentid[bid]),
        "world_xyz": vec(data.xpos[bid]),
    }

    result["scene_bodies"].append(body)

    print(
        "BODY",
        bid,
        name,
        "XYZ",
        body["world_xyz"]
    )

# -------------------------------------------------
# 4. 所有几何体、颜色、碰撞属性
# -------------------------------------------------

print("\n===== SCENE GEOMETRIES =====")

for gid in range(model.ngeom):

    name = obj_name(
        mujoco.mjtObj.mjOBJ_GEOM,
        gid
    )

    bid = int(model.geom_bodyid[gid])

    rgba = model.geom_rgba[gid].copy()

    geom = {
        "id": gid,
        "name": name,
        "body": obj_name(
            mujoco.mjtObj.mjOBJ_BODY,
            bid
        ),
        "type": int(model.geom_type[gid]),
        "size": vec(model.geom_size[gid]),
        "world_xyz": vec(data.geom_xpos[gid]),
        "rgba": vec(rgba),
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(model.geom_conaffinity[gid]),
    }

    result["scene_geometries"].append(geom)

    print(
        "GEOM",
        gid,
        name,
        "BODY",
        geom["body"],
        "TYPE",
        geom["type"],
        "SIZE",
        geom["size"],
        "XYZ",
        geom["world_xyz"],
        "RGBA",
        geom["rgba"]
    )

    # 红色球体候选
    if (
        model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE
        and rgba[0] > 0.5
        and rgba[0] > rgba[1] * 1.3
        and rgba[0] > rgba[2] * 1.3
        and rgba[3] > 0
    ):
        result["visual_markers"].append(geom)

# -------------------------------------------------
# 5. 读取上一阶段候选
# -------------------------------------------------

previous = json.loads(
    REPORT.read_text(encoding="utf-8")
)

result["previous_candidates"] = {}

print("\n===== PREVIOUS CAMERA CANDIDATES =====")

for name in ("front_cam", "wrist_cam"):

    item = previous["cameras"][name]

    result["previous_candidates"][name] = {
        "baseline": item["baseline"],
        "selected": item["selected"],
        "candidate_selected": item["candidate_selected"],
    }

    print("\nCAMERA:", name)
    print("BASELINE_IOU:", item["baseline"]["iou"])
    print("SELECTED_IOU:", item["selected"]["iou"])
    print(
        "SELECTED_QUATERNION:",
        item["selected"]["quaternion_wxyz"]
    )
    print(
        "SELECTED_FOVY:",
        item["selected"]["fovy"]
    )

# -------------------------------------------------
# 6. 红色球体汇总
# -------------------------------------------------

print("\n===== RED SPHERE CANDIDATES =====")

for geom in result["visual_markers"]:
    print(
        "NAME:", geom["name"],
        "BODY:", geom["body"],
        "XYZ:", geom["world_xyz"],
        "SIZE:", geom["size"],
        "COLLISION:",
        geom["contype"],
        geom["conaffinity"]
    )

print(
    "RED_SPHERE_CANDIDATE_COUNT:",
    len(result["visual_markers"])
)

# -------------------------------------------------
# 7. 场景结构数量
# -------------------------------------------------

result["counts"] = {
    "bodies": int(model.nbody),
    "geoms": int(model.ngeom),
    "joints": int(model.njnt),
    "cameras": int(model.ncam),
}

sha_after = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert sha_before == sha_after, (
    "ORIGINAL_XML_CHANGED"
)

result["scene_sha256_after"] = sha_after

OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("BODY_COUNT:", model.nbody)
print("GEOM_COUNT:", model.ngeom)
print("JOINT_COUNT:", model.njnt)
print("CAMERA_COUNT:", model.ncam)
print(
    "RED_SPHERE_CANDIDATE_COUNT:",
    len(result["visual_markers"])
)
print("REPORT:", OUT)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.1 COMPLETE ==========")
