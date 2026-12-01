import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_pick_place.xml"
)

SOURCE = (
    OUT
    / "b386_8_13_pose_search_v2_20261108_211730_129665.json"
)

assert SCENE.is_file(), "SCENE_NOT_FOUND"
assert SOURCE.is_file(), "SOURCE_REPORT_NOT_FOUND"

with SOURCE.open(encoding="utf-8") as f:
    source = json.load(f)

candidates = source["top_five_distinct_episodes"]
assert len(candidates) == 5

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.opt.gravity[2] < 0

original_contype = m.geom_contype.copy()
original_affinity = m.geom_conaffinity.copy()

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, f"NOT_FOUND: {name}"
    return int(i)

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid),
        )
        or f"geom_{gid}"
    )

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in JOINTS
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

aids = np.array([
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in JOINTS
])

fixed = {
    get_id(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in (
        "fixed_jaw_sph_tip1",
        "fixed_jaw_sph_tip2",
        "fixed_jaw_sph_tip3",
    )
}

moving = {
    get_id(mujoco.mjtObj.mjOBJ_GEOM, n)
    for n in (
        "moving_jaw_sph_tip1",
        "moving_jaw_sph_tip2",
        "moving_jaw_sph_tip3",
    )
}

oj = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

ob = int(m.jnt_bodyid[oj])
oq = int(m.jnt_qposadr[oj])
ov = int(m.jnt_dofadr[oj])

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == ob
}

assert object_geoms

BASE = np.array(source["target_xyz"], dtype=float)

# 仅用于诊断的水平位置偏移，单位米
OFFSETS = [
    (0.0, 0.0),
    (-0.008, 0.0),
    (0.008, 0.0),
    (0.0, -0.008),
    (0.0, 0.008),
    (-0.008, -0.008),
    (-0.008, 0.008),
    (0.008, -0.008),
    (0.008, 0.008),
]

def contacts():
    fixed_tip = False
    moving_tip = False
    contact_names = set()
    max_penetration = 0.0

    for k in range(d.ncon):
        c = d.contact[k]
        g1 = int(c.geom1)
        g2 = int(c.geom2)

        if g1 not in object_geoms and g2 not in object_geoms:
            continue

        other = g2 if g1 in object_geoms else g1

        # 排除桌面接触；这里只检查机器人与方块。
        if int(m.geom_bodyid[other]) == 0:
            continue

        contact_names.add(geom_name(other))

        max_penetration = max(
            max_penetration,
            max(0.0, -float(c.dist)),
        )

        fixed_tip |= other in fixed
        moving_tip |= other in moving

    return {
        "fixed": bool(fixed_tip),
        "moving": bool(moving_tip),
        "dual": bool(fixed_tip and moving_tip),
        "max_penetration_m": float(max_penetration),
        "names": sorted(contact_names),
    }

def run_one(candidate, dx, dy):
    q = np.asarray(
        candidate["mujoco_q_rad"],
        dtype=float,
    )

    assert q.shape == (6,)
    assert np.isfinite(q).all()

    mujoco.mj_resetData(m, d)

    d.qpos[qids] = q
    d.ctrl[aids] = q
    d.qvel[:] = 0

    target_xy = BASE[:2] + [dx, dy]

    d.qpos[oq:oq+3] = [
        float(target_xy[0]),
        float(target_xy[1]),
        0.125,
    ]

    d.qpos[oq+3:oq+7] = [1, 0, 0, 0]
    d.qvel[ov:ov+6] = 0

    mujoco.mj_forward(m, d)

    initial = contacts()
    placed = d.xpos[ob].copy()

    # 保持姿态，等待自由方块自然沉降。
    for _ in range(100):
        mujoco.mj_step(m, d)

    settled = d.xpos[ob].copy()
    settle_contact = contacts()

    initial_drift = float(
        np.linalg.norm(
            settled[:2] - placed[:2]
        )
    )

    dual_steps = 0
    fixed_steps = 0
    moving_steps = 0
    hold_dual_steps = 0
    longest_dual = 0
    current_dual = 0

    contact_counts = {}

    def sample(phase):
        nonlocal dual_steps
        nonlocal fixed_steps
        nonlocal moving_steps
        nonlocal hold_dual_steps
        nonlocal longest_dual
        nonlocal current_dual

        c = contacts()

        fixed_steps += int(c["fixed"])
        moving_steps += int(c["moving"])
        dual_steps += int(c["dual"])

        if phase == "hold":
            hold_dual_steps += int(c["dual"])

        current_dual = (
            current_dual + 1 if c["dual"] else 0
        )

        longest_dual = max(
            longest_dual,
            current_dual,
        )

        for name in c["names"]:
            contact_counts[name] = (
                contact_counts.get(name, 0) + 1
            )

    # 物理闭合：300 个物理步。
    for angle in np.linspace(float(q[5]), -0.10, 25):
        d.ctrl[aids[5]] = float(angle)

        for _ in range(12):
            mujoco.mj_step(m, d)
            sample("closure")

    # 保持夹持：100 个物理步。
    for _ in range(100):
        mujoco.mj_step(m, d)
        sample("hold")

    final_xyz = d.xpos[ob].copy()

    # 不将初始穿透或双侧接触缺失判为成功。
    initial_clear = (
        initial["max_penetration_m"] < 0.0005
    )

    candidate_pass = bool(
        initial_clear
        and initial_drift < 0.01
        and longest_dual >= 10
        and hold_dual_steps >= 10
    )

    return {
        "episode": int(candidate["episode"]),
        "sample_index": int(candidate["sample_index"]),
        "offset_xy_m": [float(dx), float(dy)],
        "initial_penetration_m": (
            initial["max_penetration_m"]
        ),
        "initial_contacts": initial["names"],
        "settled_contacts": settle_contact["names"],
        "settling_xy_drift_m": initial_drift,
        "fixed_tip_steps": fixed_steps,
        "moving_tip_steps": moving_steps,
        "dual_tip_steps": dual_steps,
        "longest_dual_run": longest_dual,
        "hold_dual_steps": hold_dual_steps,
        "final_gripper_rad": float(d.qpos[qids[5]]),
        "final_object_xyz": final_xyz.tolist(),
        "contact_counts": contact_counts,
        "initial_clear": initial_clear,
        "candidate_pass": candidate_pass,
    }

print("========== B386.8.16 BATCH GRASP SCREEN ==========")
print("CANDIDATES:", len(candidates))
print("OFFSETS_PER_CANDIDATE:", len(OFFSETS))
print("TOTAL_TESTS:", len(candidates) * len(OFFSETS))
print("GRAVITY:", m.opt.gravity.tolist())
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

results = []

for candidate in candidates:
    ep = candidate["episode"]

    for dx, dy in OFFSETS:
        result = run_one(candidate, dx, dy)
        results.append(result)

    subset = [
        r for r in results
        if r["episode"] == ep
    ]

    best = sorted(
        subset,
        key=lambda r: (
            not r["candidate_pass"],
            not r["initial_clear"],
            -r["hold_dual_steps"],
            -r["dual_tip_steps"],
            r["initial_penetration_m"],
        ),
    )[0]

    print(
        "EPISODE:", ep,
        "BEST_OFFSET:", best["offset_xy_m"],
        "INITIAL_PENETRATION_M:",
        round(best["initial_penetration_m"], 6),
        "DUAL_STEPS:", best["dual_tip_steps"],
        "HOLD_DUAL:", best["hold_dual_steps"],
        "SCREEN_PASS:", best["candidate_pass"],
    )

assert np.array_equal(
    original_contype, m.geom_contype
)
assert np.array_equal(
    original_affinity, m.geom_conaffinity
)

ranked = sorted(
    results,
    key=lambda r: (
        not r["candidate_pass"],
        not r["initial_clear"],
        -r["hold_dual_steps"],
        -r["dual_tip_steps"],
        r["initial_penetration_m"],
    ),
)

print("\n========== B386.8.16 FINAL REPORT ==========")

print("TOTAL_TESTS:", len(results))
print(
    "INITIAL_CLEAR_TESTS:",
    sum(r["initial_clear"] for r in results),
)
print(
    "ANY_DUAL_CONTACT_TESTS:",
    sum(r["dual_tip_steps"] > 0 for r in results),
)
print(
    "STABLE_DUAL_CONTACT_TESTS:",
    sum(r["hold_dual_steps"] >= 10 for r in results),
)
print(
    "SCREEN_PASS_TESTS:",
    sum(r["candidate_pass"] for r in results),
)

print("\n===== TOP FIVE CANDIDATES =====")

for i, r in enumerate(ranked[:5], 1):
    print(
        f"RANK_{i}",
        "EPISODE:", r["episode"],
        "OFFSET:", r["offset_xy_m"],
        "INITIAL_PENETRATION:",
        round(r["initial_penetration_m"], 6),
        "MOVING_TIP_STEPS:",
        r["moving_tip_steps"],
        "DUAL_STEPS:",
        r["dual_tip_steps"],
        "HOLD_DUAL:",
        r["hold_dual_steps"],
        "PASS:",
        r["candidate_pass"],
    )

best = ranked[0]

print("\n===== BEST CONTACT GEOMETRY =====")
print("BEST_EPISODE:", best["episode"])
print("BEST_OFFSET_XY_M:", best["offset_xy_m"])
print("INITIAL_CONTACTS:", best["initial_contacts"])
print("SETTLED_CONTACTS:", best["settled_contacts"])
print("CONTACT_COUNTS:", best["contact_counts"])
print("FINAL_GRIPPER_RAD:", best["final_gripper_rad"])
print("BEST_SCREEN_PASS:", best["candidate_pass"])

report = {
    "stage": "B386.8.16",
    "simulation_only": True,
    "act_autonomous_success": False,
    "ppo_training": False,
    "physical_lift_tested": False,
    "screen_pass_count": sum(
        r["candidate_pass"] for r in results
    ),
    "ranked_results": ranked,
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
path = OUT / f"b386_8_16_batch_{stamp}.json"

with path.open("x", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\nREPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_ONLY: YES")
print("GRAVITY_ENABLED: YES")
print("COLLISION_MASKS_UNCHANGED: YES")
print("XML_MODIFIED: NO")
print("ACT_TRAINING: NO")
print("PPO_TRAINING: NO")
print("HARDWARE_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_16_BATCH_SCREEN_COMPLETE")
