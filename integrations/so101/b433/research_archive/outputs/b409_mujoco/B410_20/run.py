import os
import json
import itertools
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert not os.getenv("HARDWARE_APPROVED")

BASE = Path.cwd() / "outputs/b409_mujoco"
OUT = BASE / "B410_20" / os.environ.get("PROFILE", "P01")
OUT.mkdir(parents=True, exist_ok=True)
EPISODES = tuple(int(x) for x in os.environ.get("EPISODES", "0,18").split(","))
HORIZON_MODE = int(os.environ.get("COMMIT_HORIZON", "15"))
assert HORIZON_MODE in (5, 15, 30)

spec = importlib.util.spec_from_file_location(
    "b41017", BASE / "B410_17/run.py"
)

prev = importlib.util.module_from_spec(spec)

# Load definitions without repeating B410.17.
source = (BASE / "B410_17/run.py").read_text()

anchor = "\nresults = []"
assert source.count(anchor) == 1

exec(
    compile(
        source.split(anchor)[0],
        str(BASE / "B410_17/run.py"),
        "exec"
    ),
    prev.__dict__
)

frozen = {
    str(p): prev.sha(p)
    for p in prev.FROZEN
}

TARGET_CLEARANCE = 0.012
MAX_STEPS = 160
BRAKE_START = 0.006
BRAKE_HORIZON = 30
HORIZON = 15

def run_case(ep):

    prefix = f"EP{ep:02d}"

    model_path = (
        BASE / "B410_1" /
        f"{prefix}_LIVE_MODEL.mjb"
    )

    snap_path = (
        BASE / "B410_1" /
        f"{prefix}_STEP90.npz"
    )

    with np.load(snap_path) as snap:
        w = prev.MarginWorld(snap, model_path)

    m = w.m

    live = mujoco.MjData(m)
    trial = mujoco.MjData(m)

    prev.clone_state(m, w.d, live)

    qids = np.asarray(w.qids, dtype=int)
    aids = np.asarray(w.aids, dtype=int)

    vids = np.asarray([
        m.jnt_dofadr[j]
        for j in w.jids
    ], dtype=int)

    initial_obj = live.geom_xpos[
        w.object_id
    ].copy()

    initial_clearance, pair = w.clearance(live)

    jaw = float(live.qpos[qids[5]])

    trace = []

    result = {
        "episode": ep,
        "initial_clearance_mm": initial_clearance * 1000,
        "initial_pair": pair,
        "retreat_pass": False,
        "settled_pass": False,
        "grasp_verified": False,
        "lift_verified": False,
    }

    # Search single-joint and paired-joint directions.
    directions = [np.zeros(5)]

    for j in range(5):
        for sign in (-1, 1):
            v = np.zeros(5)
            v[j] = sign
            directions.append(v)

    for a, b in itertools.combinations(range(5), 2):
        for sa, sb in itertools.product(
            (-1, 1), repeat=2
        ):
            v = np.zeros(5)
            v[a] = sa
            v[b] = sb
            directions.append(v)

    directions = np.asarray(directions)

    def forbidden(data):

        bad = []

        for ci in range(data.ncon):

            c = data.contact[ci]
            a, b = int(c.geom1), int(c.geom2)

            ba = int(m.geom_bodyid[a])
            bb = int(m.geom_bodyid[b])

            if w.object_body in (ba, bb):

                other = (
                    bb if ba == w.object_body
                    else ba
                )

                blocked = other not in (
                    0, w.object_body
                )

            elif (ba == 0) != (bb == 0):

                blocked = (
                    min(a, b), max(a, b)
                ) not in w.baseline_pairs

            else:
                blocked = ba != bb

            if blocked:
                bad.append([
                    w.name(a),
                    w.name(b)
                ])

        return bad

    def object_drift(data):

        return float(np.linalg.norm(
            data.geom_xpos[w.object_id]
            - initial_obj
        ))

    def make_target(delta):

        current = live.qpos[qids[:5]]

        target = np.r_[
            np.clip(
                current + delta,
                w.lo,
                w.hi
            ),
            jaw
        ]

        for i, aid in enumerate(aids):

            if m.actuator_ctrllimited[aid]:
                target[i] = np.clip(
                    target[i],
                    *m.actuator_ctrlrange[aid]
                )

        return target

    rejection_counts = {}

    def reject(reason):
        rejection_counts[reason] = (
            rejection_counts.get(reason, 0) + 1
        )
        return None

    def predict(target, braking=False):

        prev.clone_state(m, live, trial)

        trial.ctrl[aids] = target

        minimum = float("inf")
        peak_velocity = 0.0
        stable_tail = 0

        horizon = (
            BRAKE_HORIZON if braking else HORIZON
        )

        for _ in range(horizon):

            mujoco.mj_step(m, trial)
            mujoco.mj_forward(m, trial)

            if not np.isfinite(trial.qpos).all():
                return reject("NONFINITE_QPOS")

            if not np.isfinite(trial.qvel).all():
                return reject("NONFINITE_QVEL")

            bad = forbidden(trial)

            if bad:
                return reject(
                    "CONTACT:" + str(bad[0])
                )

            if object_drift(trial) > 0.008:
                return reject("OBJECT_DRIFT")

            distance, _ = w.clearance(trial)

            if distance <= 0:
                return reject("CLEARANCE_NONPOSITIVE")

            minimum = min(minimum, distance)
            v = float(np.max(np.abs(trial.qvel[vids])))
            ov = float(np.linalg.norm(trial.cvel[w.object_body][3:]))
            peak_velocity = max(peak_velocity, v)
            stable_tail = stable_tail + 1 if (distance >= TARGET_CLEARANCE and v <= 0.03 and ov <= 0.01) else 0

        final, pair = w.clearance(trial)

        velocity = float(np.max(
            np.abs(trial.qvel[vids])
        ))

        return {
            "target": target.copy(),
            "minimum": minimum,
            "final": final,
            "velocity": velocity,
            "pair": pair,
            "horizon": horizon,
            "peak_velocity": peak_velocity,
            "stable_tail": stable_tail,
        }

    accepted = 0
    rejected = 0
    stable = 0

    for step in range(MAX_STEPS):

        clearance, closest = w.clearance(live)

        velocity = float(np.max(
            np.abs(live.qvel[vids])
        ))

        object_velocity = float(
            np.linalg.norm(
                live.cvel[w.object_body][3:]
            )
        )

        best = None
        best_score = -float("inf")

        braking = clearance >= BRAKE_START
        if len(trace) >= 1500:
            result["status"] = "PHYSICS_BUDGET_EXHAUSTED"
            break

        phase = "BRAKE" if braking else "RETREAT"

        current = live.qpos[qids[:5]].copy()
        qvelocity = live.qvel[vids[:5]].copy()

        deltas = [
            direction * amplitude
            for amplitude in (
                0.002, 0.005, 0.015, 0.030
            )
            for direction in directions
        ]

        # Preserve the previous accepted control.
        deltas.append(
            live.ctrl[aids[:5]].copy() - current
        )

        # Explicit velocity-dependent braking.
        for gain in (
            0.005, 0.010, 0.020,
            0.040, 0.060, 0.100
        ):
            deltas.append(
                np.clip(
                    -gain * qvelocity,
                    -0.060,
                    0.060
                )
            )

        # Combine directional retreat and braking.
        if braking:
            for direction in directions:
                for amplitude in (0.005, 0.015):
                    for gain in (0.020, 0.050):
                        deltas.append(
                            np.clip(
                                amplitude * direction
                                - gain * qvelocity,
                                -0.060,
                                0.060
                            )
                        )

        deltas = np.unique(
            np.round(np.asarray(deltas), 8),
            axis=0
        )

        for delta in deltas:

            candidate = predict(
                make_target(delta),
                braking=braking
            )

            if candidate is None:
                rejected += 1
                continue

            accepted += 1

            final_gap = candidate["final"]
            minimum_gap = candidate["minimum"]
            final_velocity = candidate["velocity"]

            score = (
                2.0 * candidate["stable_tail"]
                - 8.0 * max(0.0, TARGET_CLEARANCE - final_gap)
                + min(final_gap, TARGET_CLEARANCE)
                + 0.3 * min(minimum_gap, TARGET_CLEARANCE)
                - (0.012 if braking else 0.004) * final_velocity
                - (0.008 if braking else 0.002) * candidate["peak_velocity"]
                - 0.002 * np.linalg.norm(delta)
            )

            if score > best_score:
                best = candidate
                best_score = score

        if best is None:

            # Retain a shorter-horizon safe fallback.
            # It must still pass every collision check.
            for delta in deltas:

                candidate = predict(
                    make_target(delta),
                    braking=False
                )

                if candidate is None:
                    rejected += 1
                    continue

                accepted += 1

                score = (
                    candidate["minimum"]
                    + min(candidate["final"], 0.020)
                    - 0.010 * candidate["velocity"]
                    - 0.008 * candidate["peak_velocity"]
                )

                if score > best_score:
                    best = candidate
                    best_score = score

            if best is not None:
                phase = "SAFE_FALLBACK"

        if best is None:

            result["status"] = (
                "NO_SAFE_PREDICTED_ACTION"
            )

            result["failure_phase"] = phase
            result["failure_step"] = step
            result["failure_velocity"] = velocity
            result["failure_clearance_mm"] = (
                clearance * 1000
            )

            break

        # Execute a checked constant-control prefix, never a new untested target.
        # Near a predicted stable tail, commit the entire verified horizon.
        ncommit = min(best["horizon"], HORIZON_MODE)
        if best["stable_tail"] > 0:
            ncommit = best["horizon"]
        failed = False
        for _ in range(ncommit):
            live.ctrl[aids] = best["target"]
            mujoco.mj_step(m, live)
            mujoco.mj_forward(m, live)
            if not np.isfinite(live.qpos).all() or not np.isfinite(live.qvel).all():
                result["status"] = "NONFINITE_STATE"
                failed = True
                break
            bad = forbidden(live)
            actual, pair = w.clearance(live)
            v = float(np.max(np.abs(live.qvel[vids])))
            ov = float(np.linalg.norm(live.cvel[w.object_body][3:]))
            drift = object_drift(live)
            trace.append({"step": len(trace)+1, "decision": step,
                "phase": phase, "clearance_mm": actual*1000,
                "closest_pair": pair, "joint_velocity": v,
                "object_velocity": ov, "object_drift_mm": drift*1000,
                "actual": live.qpos[qids].tolist(), "target": best["target"].tolist(),
                "predicted_joint_velocity": best["velocity"],
                "predicted_peak_velocity": best["peak_velocity"],
                "forbidden_contacts": bad})
            if bad or not np.isfinite(actual) or actual <= 0 or drift > 0.008:
                result["status"] = "ACTUAL_COLLISION_OR_DRIFT"
                failed = True
                break
            stable = stable + 1 if (actual >= TARGET_CLEARANCE and v <= 0.03 and ov <= 0.01) else 0
            if stable >= 20:
                result.update(retreat_pass=True, settled_pass=True, status="SAFE_START_PASS")
                break
        if failed or result["settled_pass"]:
            break
        if step % 5 == 0:
            print(prefix, "DECISION", step, "PHYSICS", len(trace), "GAP_MM", round(actual*1000,4), "VEL", round(v,5), "STABLE", stable, flush=True)

    else:
        result["status"] = "RETREAT_BUDGET_EXHAUSTED"

    final_clearance, final_pair = w.clearance(live)

    result["final_clearance_mm"] = (
        final_clearance * 1000
    )

    result["final_pair"] = final_pair
    result["accepted_predictions"] = accepted
    result["rejected_predictions"] = rejected
    result["physics_steps"] = len(trace)
    result["stable_steps"] = stable
    result["rejection_counts"] = rejection_counts

    result["clearance_target_pass"] = bool(
        final_clearance >= TARGET_CLEARANCE
    )

    result["final_object_velocity"] = float(
        np.linalg.norm(
            live.cvel[w.object_body][3:]
        )
    )

    result["velocity_target_pass"] = bool(
        np.max(np.abs(live.qvel[vids])) <= 0.03
    )

    result["final_joint_velocity"] = float(
        np.max(np.abs(live.qvel[vids]))
    )

    result["object_drift_mm"] = (
        object_drift(live) * 1000
    )

    result["final_object_xyz"] = (
        live.geom_xpos[w.object_id].tolist()
    )

    if result["settled_pass"]:

        state_type = (
            mujoco.mjtState.mjSTATE_INTEGRATION
        )

        state = np.empty(
            mujoco.mj_stateSize(m, state_type)
        )

        mujoco.mj_getState(
            m, live, state, state_type
        )

        np.savez_compressed(
            OUT / f"{prefix}_SAFE_START.npz",
            episode=ep,
            qpos=live.qpos.copy(),
            qvel=live.qvel.copy(),
            ctrl=live.ctrl.copy(),
            integration_state=state,
            time=live.time,
            object_xyz=live.geom_xpos[
                w.object_id
            ].copy(),
            object_rotation=live.geom_xmat[
                w.object_id
            ].copy(),
            clearance_mm=final_clearance * 1000,
        )

    (OUT / f"{prefix}_TRACE.json").write_text(
        json.dumps(trace, indent=2)
    )

    return result


results = []

for ep in EPISODES:

    print(
        f"\n========== B410.20 EP{ep:02d} ==========",
        flush=True
    )

    try:
        case = run_case(ep)

    except Exception as exc:
        case = {
            "episode": ep,
            "status": "ERROR",
            "reason": repr(exc),
            "retreat_pass": False,
            "settled_pass": False,
        }

    results.append(case)

    print(
        "CASE:",
        json.dumps(case, ensure_ascii=False),
        flush=True
    )

assert frozen == {
    str(p): prev.sha(p)
    for p in prev.FROZEN
}

summary = {
    "stage": "B410.20",
    "episodes": results,
    "retreat_pass": sum(
        bool(r.get("retreat_pass"))
        for r in results
    ),
    "settled_pass": sum(
        bool(r.get("settled_pass"))
        for r in results
    ),
    "ep56_frozen": "UNMODIFIED",
    "active_scale": 0.0,
    "hardware": False,
    "grasp": "NOT_TESTED",
    "lift": "NOT_TESTED",
}

(OUT / "B410_20_FINAL.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== B410.20 FINAL ==========")
print("RETREAT_PASS:", summary["retreat_pass"], "/2")
print("SETTLED_PASS:", summary["settled_pass"], "/2")
print("EP56_FROZEN: UNMODIFIED")
print("ACTIVE_SCALE: 0.0")
print("REAL_HARDWARE: NO")
print("GRASP_LIFT: NOT_TESTED")
