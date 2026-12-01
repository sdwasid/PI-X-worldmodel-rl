import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_26_descent")
OUT.mkdir(parents=True, exist_ok=True)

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
    "outputs/b392_mujoco/"
    "b392_22_dynamic/"
    "B392_22_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())

assert previous["summary"]["passed"]

record = source["records"][45]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in names
]

assert all(j >= 0 for j in jids)

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

limits = np.array([
    m.jnt_range[j]
    for j in jids
])

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

q = np.deg2rad(
    np.asarray(
        previous["summary"]["final_q_deg"],
        dtype=float
    )
)

# Keep gripper opening fixed.
gripper_q = float(q[5])

fixed_names = [
    f"fixed_jaw_sph_tip{i}"
    for i in (1, 2, 3)
]

moving_names = [
    f"moving_jaw_sph_tip{i}"
    for i in (1, 2, 3)
]

tip_ids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    for name in fixed_names + moving_names
]

assert all(g >= 0 for g in tip_ids)

robot_bodies = {
    int(m.jnt_bodyid[j])
    for j in jids
}

# Compute descendants without modifying a set during iteration.
for bid in range(1, m.nbody):
    parent = int(m.body_parentid[bid])

    while parent > 0:
        if parent in robot_bodies:
            robot_bodies.add(bid)
            break
        parent = int(m.body_parentid[parent])

robot_geoms = {
    gid for gid in range(m.ngeom)
    if int(m.geom_bodyid[gid]) in robot_bodies
}

object_geoms = {
    gid for gid in range(m.ngeom)
    if int(m.geom_bodyid[gid]) == ob
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or f"geom_{gid}"
    )

# In-memory conservative collision audit:
# enable the two previously excluded moving jaw boxes.
for name in (
    "moving_jaw_box2",
    "moving_jaw_box3"
):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def forward(qvalue):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = qvalue
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def tip_positions(qvalue):
    forward(qvalue)
    return np.array([
        d.geom_xpos[gid].copy()
        for gid in tip_ids
    ])

def tip_center(qvalue):
    return tip_positions(qvalue).mean(axis=0)

def collision_report(qvalue):
    forward(qvalue)

    collisions = []

    for c in d.contact[:d.ncon]:

        # Ignore tiny numerical penetration below 0.05 mm.
        if c.dist >= -0.00005:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        category = None

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            category = "ENVIRONMENT"

        elif (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            category = "OBJECT"

        elif ar and br:
            category = "INTERNAL"

        if category:
            collisions.append({
                "type": category,
                "geom1": geom_name(a),
                "geom2": geom_name(b),
                "penetration_mm": float(
                    -c.dist * 1000
                )
            })

    return collisions

def jacobian(qvalue):
    # Finite-difference Jacobian of the jaw-tip midpoint.
    J = np.zeros((3, 5))
    eps = 1e-5

    for i in range(5):
        qp = qvalue.copy()
        qm = qvalue.copy()

        qp[i] += eps
        qm[i] -= eps

        J[:, i] = (
            tip_center(qp)
            - tip_center(qm)
        ) / (2 * eps)

    return J

step_mm = 0.5
target_descent_mm = 15.0
max_steps = int(target_descent_mm / step_mm)

damping = 0.02
max_joint_step_deg = 1.0

initial_center = tip_center(q)
initial_tips = tip_positions(q)

object_top_z = float(
    xyz[2] + m.geom_size[og][2]
)

# Object orientation in this scene is checked through
# the existing MuJoCo pose, rather than assumed fixed.
forward(q)
object_center = d.geom_xpos[og].copy()
object_R = d.geom_xmat[og].reshape(3, 3).copy()

def metrics(qvalue):
    tips = tip_positions(qvalue)

    center = tips.mean(axis=0)

    fixed = tips[:3].mean(axis=0)
    moving = tips[3:].mean(axis=0)

    return {
        "center_world_m": center.tolist(),
        "center_shift_mm": (
            (center - initial_center) * 1000
        ).tolist(),
        "tip_min_z_mm": float(
            tips[:, 2].min() * 1000
        ),
        "tip_clearance_mm": float(
            (tips[:, 2].min() - object_top_z) * 1000
        ),
        "jaw_height_diff_mm": float(
            abs(fixed[2] - moving[2]) * 1000
        ),
        "jaw_center_xy_error_mm": float(
            np.linalg.norm(
                center[:2] - object_center[:2]
            ) * 1000
        ),
    }

records = []
failure = None

print("=" * 76)
print("B392.26 STATIC CARTESIAN DESCENT VALIDATION")
print("=" * 76)

print("TARGET_DESCENT_MM:", target_descent_mm)
print("STEP_MM:", step_mm)
print("START_Q_DEG:", np.rad2deg(q).tolist())

start_metrics = metrics(q)
print("START_METRICS:", start_metrics)

for step in range(1, max_steps + 1):

    desired_center = initial_center.copy()
    desired_center[2] -= step * step_mm / 1000

    # Iteratively solve for the next Cartesian target.
    candidate = q.copy()
    solved = False

    for iteration in range(40):

        current_center = tip_center(candidate)
        error = desired_center - current_center

        if np.linalg.norm(error) <= 0.00015:
            solved = True
            break

        J = jacobian(candidate)

        A = (
            J @ J.T
            + damping**2 * np.eye(3)
        )

        dq = J.T @ np.linalg.solve(A, error)

        dq = np.clip(
            dq,
            -np.deg2rad(max_joint_step_deg),
            np.deg2rad(max_joint_step_deg)
        )

        candidate[:5] += dq
        candidate[5] = gripper_q

        if np.any(
            candidate < limits[:, 0]
        ) or np.any(
            candidate > limits[:, 1]
        ):
            failure = "JOINT_LIMIT"
            break

    if failure:
        break

    if not solved:
        failure = "IK_NOT_CONVERGED"
        break

    # Validate intermediate configurations, not just
    # the endpoint of the joint-space step.
    delta_deg = np.rad2deg(candidate - q)

    subdivisions = max(
        1,
        int(
            np.ceil(
                np.max(np.abs(delta_deg)) / 0.25
            )
        )
    )

    blocked = False

    for k in range(1, subdivisions + 1):

        alpha = k / subdivisions
        intermediate = q + alpha * (candidate - q)

        collisions = collision_report(intermediate)

        if collisions:
            failure = "COLLISION"
            blocked = True
            print(
                "FIRST_COLLISION:",
                collisions[:5]
            )
            break

    if blocked:
        break

    q = candidate

    info = metrics(q)

    records.append({
        "step": step,
        "requested_descent_mm": step * step_mm,
        "q_deg": np.rad2deg(q).tolist(),
        **info
    })

    print(
        f"STEP={step:02d}",
        f"DESCENT={step * step_mm:.1f}mm",
        f"CLEARANCE={info['tip_clearance_mm']:.3f}mm",
        f"XY_ERROR={info['jaw_center_xy_error_mm']:.3f}mm",
        f"HEIGHT_DIFF={info['jaw_height_diff_mm']:.3f}mm"
    )

final_metrics = metrics(q)

completed = len(records) == max_steps

# Static clearance and geometry checks only.
passed = bool(
    completed
    and failure is None
    and final_metrics["tip_clearance_mm"] >= 5.0
    and final_metrics["jaw_height_diff_mm"] <= 5.0
    and final_metrics["jaw_center_xy_error_mm"] <= 5.0
)

result = {
    "stage": "B392.26",
    "passed": passed,
    "failure_reason": failure,
    "target_descent_mm": target_descent_mm,
    "completed_descent_mm": len(records) * step_mm,
    "start_q_deg": np.rad2deg(
        np.asarray(
            previous["summary"]["final_q_deg"],
            dtype=float
        ) * np.pi / 180
    ).tolist(),
    "final_q_deg": np.rad2deg(q).tolist(),
    "start_metrics": start_metrics,
    "final_metrics": final_metrics,
    "records": records,
    "static_path_only": True,
    "dynamic_descent_verified": False,
    "grasp_verified": False,
    "original_xml_modified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

# Correctly record the original start pose in degrees.
result["start_q_deg"] = previous[
    "summary"
]["final_q_deg"]

output = OUT / "B392_26_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("PASSED:", passed)
print("FAILURE_REASON:", failure)
print(
    "COMPLETED_DESCENT_MM:",
    len(records) * step_mm
)
print(
    "FINAL_TIP_CLEARANCE_MM:",
    final_metrics["tip_clearance_mm"]
)
print(
    "FINAL_XY_ERROR_MM:",
    final_metrics["jaw_center_xy_error_mm"]
)
print(
    "FINAL_HEIGHT_DIFF_MM:",
    final_metrics["jaw_height_diff_mm"]
)
print(
    "FINAL_Q_DEG:",
    np.rad2deg(q).tolist()
)
print("DYNAMIC_DESCENT_VERIFIED: False")
print("GRASP_VERIFIED: False")
print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.26 COMPLETE")
