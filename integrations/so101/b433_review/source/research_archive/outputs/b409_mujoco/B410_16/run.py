import os
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert not os.environ.get("HARDWARE_APPROVED")

BASE = Path("outputs/b409_mujoco")
OUT = BASE / "B410_16" / os.environ.get("PROFILE", "P01")
OUT.mkdir(parents=True, exist_ok=True)

STEP_RAD = float(os.environ.get("STEP_RAD", "0.005"))
SUBSTEPS = int(os.environ.get("SUBSTEPS", "1"))
INITIAL_MODE = os.environ.get("INITIAL_MODE", "DIRECT")

assert 0.0 < STEP_RAD <= 0.020
assert 1 <= SUBSTEPS <= 10

spec = importlib.util.spec_from_file_location(
    "planner", BASE / "B410_5/run.py"
)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)

FROZEN = [
    BASE / "B409_4/scene_b409_bin1_physical.xml",
    BASE / "B409_8/B409_8_EP56_YM2.py",
    BASE / "B409_9/EP56/B409_9_EP56.json",
]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

before = {str(p): sha(p) for p in FROZEN}

assert sha(FROZEN[0]) == planner.EXPECTED_SCENE_HASH
assert json.loads(FROZEN[2].read_text()).get(
    "b611_phase"
) == "COMPLETE"

EPISODES = (0, 18)

def run_case(ep):
    prefix = f"EP{ep:02d}"

    snap_path = BASE / "B410_1" / f"{prefix}_STEP90.npz"
    model_path = BASE / "B410_1" / f"{prefix}_LIVE_MODEL.mjb"
    route_path = BASE / "B410_14" / f"{prefix}_PRECONTACT_ROUTE.json"

    route = np.asarray(
        json.loads(route_path.read_text()),
        dtype=float
    )

    assert route.ndim == 2 and route.shape[1] == 5
    assert np.isfinite(route).all()

    with np.load(snap_path) as snap:
        w = planner.StaticPlanningWorld(snap, model_path)

    m, d = w.m, w.d

    qids = np.asarray(w.qids, dtype=int)
    aids = np.asarray(w.aids, dtype=int)

    assert np.max(np.abs(route[0] - d.qpos[qids[:5]])) < 1e-6

    initial_obj = d.geom_xpos[w.object_id].copy()

    fixed_ids = set()
    moving_ids = set()

    for g in range(m.ngeom):
        name = mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or ""

        if name.startswith("fixed_jaw_sph_tip"):
            fixed_ids.add(g)

        if name.startswith("moving_jaw_sph_tip"):
            moving_ids.add(g)

    assert fixed_ids and moving_ids

    records = []
    stage = "APPROACH"
    ticks = 0
    max_error = 0.0
    max_drift = 0.0
    max_force = 0.0

    def contacts():
        fixed_force = 0.0
        moving_force = 0.0
        fixed_normals = []
        moving_normals = []
        bad = []

        for i in range(d.ncon):
            c = d.contact[i]

            a, b = int(c.geom1), int(c.geom2)
            ba = int(m.geom_bodyid[a])
            bb = int(m.geom_bodyid[b])

            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, force)
            normal = max(0.0, float(force[0]))

            if w.object_body in (ba, bb):
                other = b if ba == w.object_body else a
                other_body = int(m.geom_bodyid[other])

                if other_body in (0, w.object_body):
                    continue

                if stage == "APPROACH":
                    bad.append("EARLY_OBJECT_CONTACT")

                elif other in fixed_ids:
                    fixed_force += normal
                    fixed_normals.append(
                        np.asarray(c.frame[:3]).copy()
                        * (1 if ba == w.object_body else -1)
                    )

                elif other in moving_ids:
                    moving_force += normal
                    moving_normals.append(
                        np.asarray(c.frame[:3]).copy()
                        * (1 if ba == w.object_body else -1)
                    )

                else:
                    bad.append("NONPAD_OBJECT_CONTACT")

            elif (ba == 0) != (bb == 0):
                pair = (min(a, b), max(a, b))

                if pair not in w.baseline_pairs:
                    names = [
                        mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_GEOM, x
                        )
                        for x in (a, b)
                    ]
                    bad.append("NEW_WORLD_CONTACT:" + str(names))

        opposing = any(
            float(np.dot(x, y)) <= -0.80
            for x in fixed_normals
            for y in moving_normals
        )

        return fixed_force, moving_force, opposing, bad

    def advance(target, phase):
        nonlocal ticks, max_error, max_drift, max_force

        target = np.asarray(target, dtype=float).copy()

        assert target.shape == (6,)
        assert np.isfinite(target).all()

        for i, aid in enumerate(aids):
            if m.actuator_ctrllimited[aid]:
                target[i] = np.clip(
                    target[i], *m.actuator_ctrlrange[aid]
                )

            jid = w.jids[i]

            if m.jnt_limited[jid]:
                target[i] = np.clip(
                    target[i], *m.jnt_range[jid]
                )

        d.ctrl[aids] = target

        for _ in range(SUBSTEPS if phase == "APPROACH" else 10):
            mujoco.mj_step(m, d)

            if not np.isfinite(d.qpos).all():
                raise RuntimeError("NONFINITE_QPOS")

            if not np.isfinite(d.qvel).all():
                raise RuntimeError("NONFINITE_QVEL")

            ff, mf, opposing, bad = contacts()

            if bad or max(ff, mf) > 12.0:
                details = []

                for ci in range(d.ncon):
                    c = d.contact[ci]
                    cf = np.zeros(6)
                    mujoco.mj_contactForce(m, d, ci, cf)

                    details.append({
                        "geom1": mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_GEOM,
                            int(c.geom1)),
                        "geom2": mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_GEOM,
                            int(c.geom2)),
                        "distance_mm": float(c.dist * 1000),
                        "force_N": float(cf[0]),
                    })

                records.append({
                    "event": "PHYSICS_STEP_REJECTED",
                    "phase": phase,
                    "time": float(d.time),
                    "reason": bad,
                    "actual": d.qpos[qids].tolist(),
                    "target": target.tolist(),
                    "qvel": d.qvel.tolist(),
                    "object_xyz": d.geom_xpos[w.object_id].tolist(),
                    "contacts": details,
                })

                raise RuntimeError(
                    ";".join(bad) if bad
                    else "CONTACT_FORCE_LIMIT"
                )

        mujoco.mj_forward(m, d)

        ff, mf, opposing, bad = contacts()

        error = float(
            np.max(
                np.abs(d.qpos[qids[:5]] - target[:5])
            )
        )

        drift = float(
            np.linalg.norm(
                d.geom_xpos[w.object_id] - initial_obj
            ) * 1000
        )

        ticks += 1

        max_error = max(max_error, error)
        max_drift = max(max_drift, drift)
        max_force = max(max_force, ff, mf)

        records.append({
            "tick": ticks,
            "phase": phase,
            "tracking_error_rad": error,
            "object_drift_mm": drift,
            "fixed_force_N": ff,
            "moving_force_N": mf,
            "opposing": opposing,
            "actual": d.qpos[qids].tolist(),
            "target": target.tolist(),
            "object_xyz": d.geom_xpos[w.object_id].tolist(),
        })

        if bad:
            raise RuntimeError(";".join(bad))

        if max(ff, mf) > 12.0:
            raise RuntimeError("CONTACT_FORCE_LIMIT")

        if drift > 8.0:
            raise RuntimeError("OBJECT_DRIFT_LIMIT")

        return error, ff, mf, opposing

    result = {
        "episode": ep,
        "route_waypoints": len(route),
        "completed_waypoints": 0,
        "approach_pass": False,
        "dual_contact_pass": False,
        "stable_grasp_pass": False,
        "lift_verified": False,
    }

    try:
        jaw = float(d.qpos[qids[5]])

        records.append({
            "event": "INITIAL_STATE",
            "profile": os.environ.get("PROFILE"),
            "step_rad": STEP_RAD,
            "substeps": SUBSTEPS,
            "initial_mode": INITIAL_MODE,
            "qpos": d.qpos.tolist(),
            "qvel": d.qvel.tolist(),
            "ctrl": d.ctrl.tolist(),
            "object_xyz": initial_obj.tolist(),
        })

        if INITIAL_MODE == "BLEND":
            original_ctrl = d.ctrl[aids].copy()
            hold_target = d.qpos[qids].copy()

            for alpha in np.linspace(0.0, 1.0, 20):
                target = (
                    (1.0 - alpha) * original_ctrl
                    + alpha * hold_target
                )
                advance(target, stage)

        # Continuous waypoint tracking.
        for index, waypoint in enumerate(route):
            for attempt in range(3000):

                actual = d.qpos[qids[:5]].copy()

                delta = waypoint - actual
                norm = float(np.max(np.abs(delta)))
                if norm > STEP_RAD:
                    delta *= STEP_RAD / norm

                target = np.r_[actual + delta, jaw]

                advance(target, stage)

                remaining = np.max(
                    np.abs(d.qpos[qids[:5]] - waypoint)
                )

                if remaining <= 0.008:
                    break

            else:
                raise RuntimeError(
                    f"WAYPOINT_TIMEOUT:{index}"
                )

            result["completed_waypoints"] = index + 1

        goal = route[-1].copy()

        # Endpoint settling before closure.
        for _ in range(20):
            err, _, _, _ = advance(
                np.r_[goal, jaw], stage
            )

        if err > 0.008:
            raise RuntimeError("ENDPOINT_TRACKING_ERROR")

        result["approach_pass"] = True

        # Determine actual jaw closing direction by FK
        # using separate data, not the live state.
        test = mujoco.MjData(m)

        jid = w.jids[5]
        aid = aids[5]

        lo = max(
            m.jnt_range[jid, 0],
            m.actuator_ctrlrange[aid, 0]
        )

        hi = min(
            m.jnt_range[jid, 1],
            m.actuator_ctrlrange[aid, 1]
        )

        def gap(q):
            test.qpos[:] = d.qpos
            test.qvel[:] = 0.0
            test.qpos[qids[5]] = q

            mujoco.mj_forward(m, test)

            return float(np.linalg.norm(
                test.geom_xpos[w.fid]
                - test.geom_xpos[w.mid]
            ))

        qm = max(lo, jaw - 0.005)
        qp = min(hi, jaw + 0.005)

        sign = -1.0 if gap(qm) < gap(qp) else 1.0

        result["close_sign"] = sign

        stage = "CLOSE"
        streak = 0
        jaw_cmd = jaw

        for _ in range(350):
            jaw_cmd = float(np.clip(
                jaw_cmd + sign * 0.002,
                lo, hi
            ))

            _, ff, mf, opposing = advance(
                np.r_[goal, jaw_cmd], stage
            )

            balanced = (
                ff >= 0.8
                and mf >= 0.8
                and opposing
            )

            streak = streak + 1 if balanced else 0

            if streak >= 3:
                result["dual_contact_pass"] = True
                break

            if jaw_cmd in (lo, hi):
                break

        if not result["dual_contact_pass"]:
            raise RuntimeError("DUAL_CONTACT_NOT_REACHED")

        stage = "HOLD"

        for _ in range(30):
            _, ff, mf, opposing = advance(
                np.r_[goal, jaw_cmd], stage
            )

            if min(ff, mf) < 0.8 or not opposing:
                raise RuntimeError("HOLD_CONTACT_LOST")

        result["stable_grasp_pass"] = True
        result["status"] = "STABLE_GRASP_PASS"

    except Exception as exc:
        result["status"] = "FAIL"
        result["failure_stage"] = stage
        result["reason"] = str(exc)

    result["max_tracking_error_rad"] = max_error
    result["max_object_drift_mm"] = max_drift
    result["max_pad_force_N"] = max_force
    result["simulation_ticks"] = ticks

    if records:
        result["last_record"] = records[-1]

    (OUT / f"{prefix}_TRACE.json").write_text(
        json.dumps(records, indent=2)
    )

    return result

results = []

for ep in EPISODES:
    print(f"\n========== B410.16 EP{ep:02d} ==========", flush=True)

    try:
        case = run_case(ep)
    except Exception as exc:
        case = {
            "episode": ep,
            "status": "FAIL",
            "reason": repr(exc),
        }

    results.append(case)

    print(
        "CASE:",
        json.dumps(case, ensure_ascii=False),
        flush=True
    )

assert before == {str(p): sha(p) for p in FROZEN}

summary = {
    "stage": "B410.16",
    "profile": os.environ.get("PROFILE"),
    "step_rad": STEP_RAD,
    "substeps": SUBSTEPS,
    "initial_mode": INITIAL_MODE,
    "episodes": results,
    "approach_pass": sum(
        bool(r.get("approach_pass")) for r in results
    ),
    "dual_contact_pass": sum(
        bool(r.get("dual_contact_pass")) for r in results
    ),
    "stable_grasp_pass": sum(
        bool(r.get("stable_grasp_pass")) for r in results
    ),
    "lift_verified": False,
    "ep56_frozen": "UNMODIFIED",
    "active_scale": 0.0,
    "hardware": False,
}

(OUT / "B410_16_FINAL.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== B410.16 FINAL ==========")

for key in (
    "approach_pass",
    "dual_contact_pass",
    "stable_grasp_pass",
):
    print(key.upper(), ":", summary[key], "/2")

print("LIFT: NOT_TESTED")
print("EP56_FROZEN_BASELINE: UNMODIFIED")
print("ACTIVE_SCALE: 0.0")
print("REAL_HARDWARE: NO")
print("RESULT:", OUT / "B410_16_FINAL.json")
