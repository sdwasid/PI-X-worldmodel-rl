import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"

SOURCE = BASE / "scene_b386_act70_visual_v4.xml"
TARGET = BASE / "scene_b386_act70_visual_v5.xml"

assert SOURCE.is_file(), "V4_SCENE_NOT_FOUND"
assert not TARGET.exists(), "V5_ALREADY_EXISTS"

m = mujoco.MjModel.from_xml_path(str(SOURCE))
d = mujoco.MjData(m)

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, f"MISSING: {name}"
    return int(i)

gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

jid = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE

qadr = int(m.jnt_qposadr[jid])
size = m.geom_size[gid].copy()

assert np.allclose(
    size[:3],
    [0.030, 0.0175, 0.0525],
    atol=1e-6
)

# 第一个收纳盒近似中心及内部可用范围。
CX, CY = 0.32, 0.0
HALF_X, HALF_Y = 0.095, 0.080

# 桌面高度为 0.100 m。
# 物体底部留 0.5 mm 初始间隙。
Z = 0.100 + float(size[2]) + 0.0005

print("========== B386.8.62 AUTO PLACEMENT ==========")
print("PACKAGE_CENTER_Z:", round(Z, 6))

# 保证物体位于收纳盒内部。
max_dx = HALF_X - float(size[0]) - 0.005
max_dy = HALF_Y - float(size[1]) - 0.005

candidates = []

for dx in np.linspace(-max_dx, max_dx, 15):
    for dy in np.linspace(-max_dy, max_dy, 15):
        candidates.append(
            (
                float(CX + dx),
                float(CY + dy),
                float(np.hypot(dx, dy))
            )
        )

# 优先选择距离原位置较近的候选点。
candidates.sort(key=lambda p: p[2])

def object_contacts():
    result = []

    for k in range(d.ncon):
        c = d.contact[k]

        a, b = int(c.geom1), int(c.geom2)

        if gid not in (a, b):
            continue

        other = b if a == gid else a

        name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            other
        ) or f"unnamed_geom_{other}"

        result.append((name, float(c.dist)))

    return result

def reset_at(x, y):
    mujoco.mj_resetData(m, d)

    d.qpos[qadr:qadr + 3] = [x, y, Z]
    d.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]
    d.qvel[:] = 0

    # 初始化六个位置执行器，避免默认零控制目标
    # 引起机械臂不必要的大幅运动。
    for aid in range(m.nu):
        joint_id = int(m.actuator_trnid[aid, 0])
        assert joint_id >= 0

        joint_qadr = int(m.jnt_qposadr[joint_id])

        lo, hi = m.actuator_ctrlrange[aid]

        d.ctrl[aid] = np.clip(
            d.qpos[joint_qadr],
            lo,
            hi
        )

    mujoco.mj_forward(m, d)

print("CANDIDATES:", len(candidates))

best = None
initial_collision_free = 0

for x, y, displacement in candidates:

    reset_at(x, y)

    initial_contacts = object_contacts()

    # 桌面接触允许极小数值误差；
    # 其他几何体不允许超过 0.5 mm 的穿透。
    bad_contacts = [
        (name, dist)
        for name, dist in initial_contacts
        if name != "b386_table" and dist < -0.0005
    ]

    if bad_contacts:
        continue

    initial_collision_free += 1

    # 进行100步物理稳定性测试。
    for _ in range(100):
        mujoco.mj_step(m, d)

    mujoco.mj_forward(m, d)

    final_xyz = d.geom_xpos[gid].copy()

    xy_drift = float(
        np.linalg.norm(
            final_xyz[:2] - np.array([x, y])
        )
    )

    z_change = abs(float(final_xyz[2] - Z))

    final_bad = [
        (name, dist)
        for name, dist in object_contacts()
        if name != "b386_table" and dist < -0.0005
    ]

    stable = (
        np.isfinite(d.qpos).all()
        and xy_drift < 0.005
        and z_change < 0.010
        and not final_bad
    )

    if stable:
        best = (x, y, Z, displacement, xy_drift, z_change)
        break

print("\n===== SEARCH RESULT =====")

print("INITIAL_COLLISION_FREE:", initial_collision_free)

if best is None:
    print("NO_STABLE_PLACEMENT_FOUND")
    print("V5_CREATED: NO")
    print("B386_8_62_NEEDS_GEOMETRY_REVIEW")
    raise SystemExit(0)

x, y, z, displacement, xy_drift, z_change = best

print("SELECTED_XYZ:", [round(x, 6), round(y, 6), round(z, 6)])
print("XY_DISPLACEMENT_MM:", round(displacement * 1000, 3))
print("SETTLED_XY_DRIFT_MM:", round(xy_drift * 1000, 3))
print("SETTLED_Z_CHANGE_MM:", round(z_change * 1000, 3))

# 仅在验证通过后创建 V5 场景。
tree = ET.parse(SOURCE)
root = tree.getroot()

obj = root.find(".//body[@name='b386_object']")
assert obj is not None, "OBJECT_BODY_XML_NOT_FOUND"

obj.set(
    "pos",
    f"{x:.9f} {y:.9f} {z:.9f}"
)

tree.write(
    TARGET,
    encoding="utf-8",
    xml_declaration=True
)

# 编译最终 V5，复核初始状态。
verify_m = mujoco.MjModel.from_xml_path(str(TARGET))
verify_d = mujoco.MjData(verify_m)
mujoco.mj_forward(verify_m, verify_d)

verify_gid = mujoco.mj_name2id(
    verify_m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

actual = verify_d.geom_xpos[verify_gid]

assert np.allclose(
    actual,
    [x, y, z],
    atol=1e-5
), "V5_OBJECT_POSITION_MISMATCH"

assert verify_m.nu == m.nu == 6

print("\n===== FINAL REPORT =====")
print("V5_SCENE_COMPILED: PASS")
print("INITIAL_GEOMETRY: PASS")
print("PHYSICS_SETTLING: PASS")
print("V5_SCENE:", TARGET)
print("ORIGINAL_IK_SCENE_MODIFIED: NO")
print("V4_SCENE_MODIFIED: NO")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_62_COMPLETE")
