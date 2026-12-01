import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.home()
OUT = Path("outputs/b386_mujoco/b386_8_49")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    ROOT / "mujoco_menagerie"
    / "robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    if i < 0:
        raise RuntimeError(f"MISSING: {name}")
    return int(i)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, x)
    for x in JOINTS
]
qids = np.array([
    int(m.jnt_qposadr[i]) for i in jids
])

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, x)
    for x in JOINTS
]

oj = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)
oq = int(m.jnt_qposadr[oj])
ob = int(m.jnt_bodyid[oj])

fixed = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]
moving = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

IK_Q = np.array([
    -0.2308028088007109,
    -0.4507965591639376,
     0.6306494246884501,
     0.6163129191793735,
     0.01136267179840193,
     0.75,
])

def geometry():
    f = np.mean(
        [d.geom_xpos[i].copy() for i in fixed],
        axis=0
    )
    a = np.mean(
        [d.geom_xpos[i].copy() for i in moving],
        axis=0
    )
    tip = (f+a)/2
    box = d.xpos[ob].copy()
    return tip, box

renderer = mujoco.Renderer(
    m, height=480, width=640
)

panels = []

def capture(label):
    tip, box = geometry()

    print(f"\n===== {label} =====")
    print(
        "JOINT_DEG:",
        np.round(
            np.rad2deg(d.qpos[qids[:5]]), 3
        ).tolist()
    )
    print("GRIPPER_RAD:", round(float(d.qpos[qids[5]]), 5))
    print("TIP_XYZ:", np.round(tip, 5).tolist())
    print("BOX_XYZ:", np.round(box, 5).tolist())
    print(
        "TIP_BOX_DISTANCE_CM:",
        round(float(np.linalg.norm(tip-box))*100, 3)
    )

    for camera in ("front", "wrist"):
        name = f"{camera}_cam"

        renderer.update_scene(
            d, camera=name
        )
        rgb = renderer.render().copy()

        im = Image.fromarray(rgb)
        filename = OUT / f"{label}_{camera}.png"
        im.save(filename)

        print("SAVED:", filename)
        panels.append((f"{label} / {camera}", im))

print("========== B386.8.49 SCENE VISUAL CHECK ==========")

# 场景 A：复现 ACT 环境的默认 reset 和稳定过程。
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

for i, aid in enumerate(aids):
    lo, hi = m.actuator_ctrlrange[aid]
    d.ctrl[aid] = np.clip(d.qpos[qids[i]], lo, hi)

for _ in range(100):
    mujoco.mj_step(m, d)

capture("default_act_scene")

# 场景 B：此前成功 IK 实验的姿态和方块放置方式。
# 仅用于静态画面对照；不是自主抓取测试。
mujoco.mj_resetData(m, d)
d.qpos[qids] = IK_Q
d.qvel[:] = 0

mujoco.mj_forward(m, d)
tip, _ = geometry()

d.qpos[oq:oq+3] = [
    float(tip[0]),
    float(tip[1]),
    0.125,
]
d.qpos[oq+3:oq+7] = [1, 0, 0, 0]

for i, aid in enumerate(aids):
    d.ctrl[aid] = IK_Q[i]

mujoco.mj_forward(m, d)
capture("aligned_ik_scene")

# 生成 2×2 总览图。
sheet = Image.new(
    "RGB", (1280, 1020), "white"
)

draw = ImageDraw.Draw(sheet)

for i, (label, im) in enumerate(panels):
    x = (i % 2)*640
    y = (i // 2)*510

    draw.text(
        (x+10, y+8), label, fill="black"
    )
    sheet.paste(im, (x, y+30))

sheet_path = OUT / "scene_comparison.png"
sheet.save(sheet_path)

print("\n===== RESULT =====")
print("COMPARISON_IMAGE:", sheet_path)
print("IMAGES_GENERATED:", len(panels)+1)
print("ACT_INFERENCE: NO")
print("IK_SOLVER_EXECUTED: NO")
print("PHYSICS_GRASP_TEST: NO")
print("REAL_CAMERA_ALIGNMENT_VALIDATED: NO")

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("PPO_TRAINING: NO")
print("SOURCE_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

renderer.close()

print("\nB386_8_49_COMPLETE")
