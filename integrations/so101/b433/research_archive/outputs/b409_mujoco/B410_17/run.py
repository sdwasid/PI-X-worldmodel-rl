import os
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert not os.getenv("HARDWARE_APPROVED")

BASE = Path.cwd() / "outputs/b409_mujoco"
OUT = BASE / "B410_17"

FROZEN = [
    BASE / "B409_4/scene_b409_bin1_physical.xml",
    BASE / "B409_8/B409_8_EP56_YM2.py",
    BASE / "B409_9/EP56/B409_9_EP56.json",
]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

hashes = {str(p): sha(p) for p in FROZEN}

spec = importlib.util.spec_from_file_location(
    "planner", BASE / "B410_5/run.py"
)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)

assert sha(FROZEN[0]) == planner.EXPECTED_SCENE_HASH
assert json.loads(FROZEN[2].read_text()).get(
    "b611_phase"
) == "COMPLETE"

assert hasattr(mujoco, "mj_geomDistance")

class MarginWorld(planner.StaticPlanningWorld):

    def __init__(self, snap, path):
        super().__init__(snap, path)

        self.margin = 0.0
        self.pairs = []

        for a in range(self.m.ngeom):
            for b in range(a + 1, self.m.ngeom):

                ba = int(self.m.geom_bodyid[a])
                bb = int(self.m.geom_bodyid[b])

                if ba == bb:
                    continue

                enabled = (
                    int(self.m.geom_contype[a])
                    & int(self.m.geom_conaffinity[b])
                ) or (
                    int(self.m.geom_contype[b])
                    & int(self.m.geom_conaffinity[a])
                )

                if not enabled:
                    continue

                if self.object_body in (ba, bb):
                    other = bb if ba == self.object_body else ba

                    if other != 0:
                        self.pairs.append((a, b))

                elif (ba == 0) != (bb == 0):
                    if (a, b) not in self.baseline_pairs:
                        self.pairs.append((a, b))

    def name(self, g):
        return mujoco.mj_id2name(
            self.m,
            mujoco.mjtObj.mjOBJ_GEOM,
            g
        )

    def clearance(self, data):
        best = 0.05
        closest = None

        for a, b in self.pairs:
            distance = mujoco.mj_geomDistance(
                self.m, data, a, b, 0.05, None
            )

            if distance < best:
                best = float(distance)
                closest = [self.name(a), self.name(b)]

        return best, closest

    def check(self, q, return_geom=False):

        valid, why = super().check(q, True)

        if valid:
            distance, pair = self.clearance(self.d)

            if distance < self.margin:
                valid = False
                why = "INSUFFICIENT_CLEARANCE"

        return (valid, why) if return_geom else valid

    def segment_clear(self, a, b, ds=0.008):

        n = max(
            1,
            int(np.ceil(np.max(np.abs(b-a)) / ds))
        )

        return all(
            self.check(a + (b-a)*k/n)
            for k in range(1, n+1)
        )


def clone_state(m, source, dest):

    state_type = mujoco.mjtState.mjSTATE_INTEGRATION

    size = mujoco.mj_stateSize(m, state_type)
    state = np.empty(size, dtype=np.float64)

    mujoco.mj_getState(m, source, state, state_type)
    mujoco.mj_setState(m, dest, state, state_type)

    mujoco.mj_forward(m, dest)


def run_case(ep):

    prefix = f"EP{ep:02d}"

    path = BASE / "B410_1" / f"{prefix}_LIVE_MODEL.mjb"

    with np.load(
        BASE / "B410_1" / f"{prefix}_STEP90.npz"
    ) as snap:

        w = MarginWorld(snap, path)

    m = w.m

    live = mujoco.MjData(m)
    trial = mujoco.MjData(m)

    clone_state(m, w.d, live)

    route = np.asarray(json.loads(
        (BASE / "B410_14" /
         f"{prefix}_PRECONTACT_ROUTE.json").read_text()
    ), dtype=float)

    assert route.ndim == 2
    assert route.shape[1] == 5
    assert np.isfinite(route).all()

    qids = np.asarray(w.qids)
    aids = np.asarray(w.aids)

    result = {
        "episode": ep,
        "old_route_waypoints": len(route),
        "clearance_profiles": [],
        "dynamic_approach_pass": False,
        "grasp_verified": False,
        "lift_verified": False,
    }

    # Measure existing route clearance.
    for index, q in enumerate(route):

        w.margin = 0.0
        w.check(q)

        distance, pair = w.clearance(w.d)

        result["clearance_profiles"].append({
            "waypoint": index,
            "distance_mm": distance * 1000,
            "closest_pair": pair,
        })

    initial_clearance, initial_pair = w.clearance(live)

    result["initial_clearance_mm"] = (
        initial_clearance * 1000
    )
    result["initial_closest_pair"] = initial_pair

    # Replan globally using a positive clearance.
    # Endpoint has a lower clearance requirement
    # because it is intentionally a precontact pose.
    candidates = []

    for margin in (0.003, 0.002, 0.001):

        w.margin = margin

        start_ok = w.check(route[0])
        goal_ok = w.check(route[-1])

        entry = {
            "margin_mm": margin * 1000,
            "start_ok": start_ok,
            "goal_ok": goal_ok,
        }

        if start_ok and goal_ok:

            new_path, reason = planner.rrt_connect(
                w,
                route[0],
                route[-1],
                np.random.default_rng(410170 + ep),
                iterations=1200,
                step=0.10,
            )

            entry["planning_status"] = reason

            if new_path is not None:
                candidates.append((
                    margin,
                    np.asarray(new_path, dtype=float)
                ))

        else:
            entry["planning_status"] = (
                "START_OR_GOAL_MARGIN_BLOCKED"
            )

        result.setdefault(
            "replanning", []
        ).append(entry)

    # Retain original route as comparison only.
    candidates.append((0.0, route))

    traces = []
    initial = mujoco.MjData(m)
    clone_state(m, live, initial)

    def forbidden(data):
        bad = []

        for ci in range(data.ncon):

            c = data.contact[ci]
            a, b = int(c.geom1), int(c.geom2)

            ba = int(m.geom_bodyid[a])
            bb = int(m.geom_bodyid[b])

            if w.object_body in (ba, bb):

                other = bb if ba == w.object_body else ba

                blocked = other not in (0, w.object_body)

            elif (ba == 0) != (bb == 0):

                blocked = (
                    min(a,b), max(a,b)
                ) not in w.baseline_pairs

            else:
                blocked = False

            if blocked:
                force = np.zeros(6)

                mujoco.mj_contactForce(
                    m, data, ci, force
                )

                bad.append({
                    "geom1": w.name(a),
                    "geom2": w.name(b),
                    "distance_mm": float(c.dist * 1000),
                    "force_N": float(force[0]),
                })

        return bad

    for margin, candidate in candidates:

        clone_state(m, initial, live)

        completed = 0
        rejected = None
        ticks = 0

        jaw = float(live.qpos[qids[5]])

        for index, waypoint in enumerate(candidate):

            for attempt in range(2000):

                actual = live.qpos[qids[:5]].copy()

                remaining = waypoint - actual

                if np.max(np.abs(remaining)) <= 0.004:
                    completed = index + 1
                    break

                delta = remaining.copy()
                scale = max(
                    1.0,
                    np.max(np.abs(delta)) / 0.010
                )

                delta /= scale

                target = np.r_[actual + delta, jaw]

                for i, aid in enumerate(aids):

                    if m.actuator_ctrllimited[aid]:
                        target[i] = np.clip(
                            target[i],
                            *m.actuator_ctrlrange[aid]
                        )

                    jid = w.jids[i]

                    if m.jnt_limited[jid]:
                        target[i] = np.clip(
                            target[i],
                            *m.jnt_range[jid]
                        )

                # Predict on an independent physics state.
                clone_state(m, live, trial)
                trial.ctrl[aids] = target

                for _ in range(5):

                    mujoco.mj_step(m, trial)
                    mujoco.mj_forward(m, trial)

                    assert np.isfinite(trial.qpos).all()
                    assert np.isfinite(trial.qvel).all()

                    bad = forbidden(trial)

                    if bad:
                        rejected = {
                            "reason": "PREDICTED_COLLISION",
                            "waypoint": index,
                            "contacts": bad,
                        }
                        break

                if rejected:
                    break

                # Only advance live simulation if prediction passes.
                live.ctrl[aids] = target

                mujoco.mj_step(m, live)
                mujoco.mj_forward(m, live)

                assert np.isfinite(live.qpos).all()
                assert np.isfinite(live.qvel).all()

                bad = forbidden(live)
                distance, pair = w.clearance(live)

                ticks += 1

                traces.append({
                    "margin_mm": margin * 1000,
                    "waypoint": index,
                    "tick": ticks,
                    "clearance_mm": distance * 1000,
                    "closest_pair": pair,
                    "actual": live.qpos[qids].tolist(),
                    "object_xyz": live.geom_xpos[
                        w.object_id
                    ].tolist(),
                    "contacts": bad,
                })

                if bad:
                    rejected = {
                        "reason": "ACTUAL_COLLISION",
                        "contacts": bad,
                    }
                    break

            else:
                rejected = {
                    "reason": "WAYPOINT_TIMEOUT",
                    "waypoint": index,
                }

            if rejected:
                break

        entry = {
            "margin_mm": margin * 1000,
            "waypoints": len(candidate),
            "completed_waypoints": completed,
            "ticks": ticks,
            "failure": rejected,
        }

        result.setdefault(
            "dynamic_trials", []
        ).append(entry)

        if completed == len(candidate) and rejected is None:
            result["dynamic_approach_pass"] = True

            (OUT / f"{prefix}_SAFE_ROUTE.json").write_text(
                json.dumps(candidate.tolist(), indent=2)
            )

            break

    (OUT / f"{prefix}_TRACE.json").write_text(
        json.dumps(traces, indent=2)
    )

    return result


results = []

for ep in (0, 18):

    print(
        f"\n========== B410.17 EP{ep:02d} ==========",
        flush=True
    )

    try:
        case = run_case(ep)

    except Exception as exc:

        case = {
            "episode": ep,
            "dynamic_approach_pass": False,
            "error": repr(exc),
        }

    results.append(case)

    print(
        "CASE:",
        json.dumps(
            {k:v for k,v in case.items()
             if k != "clearance_profiles"},
            ensure_ascii=False
        ),
        flush=True
    )

assert hashes == {
    str(p): sha(p) for p in FROZEN
}

summary = {
    "stage": "B410.17",
    "episodes": results,
    "dynamic_approach_pass": sum(
        bool(r.get("dynamic_approach_pass"))
        for r in results
    ),
    "ep56_frozen": "UNMODIFIED",
    "active_scale": 0.0,
    "hardware": False,
    "grasp": "NOT_TESTED",
    "lift": "NOT_TESTED",
}

(OUT / "B410_17_FINAL.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== B410.17 FINAL ==========")
print("DYNAMIC_APPROACH_PASS:",
      summary["dynamic_approach_pass"], "/2")
print("EP56_FROZEN: UNMODIFIED")
print("ACTIVE_SCALE: 0.0")
print("REAL_HARDWARE: NO")
print("GRASP_LIFT: NOT_TESTED")
