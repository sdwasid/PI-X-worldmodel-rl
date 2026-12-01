import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_2_rl_env"),
)

from mujoco_residual_env import SO101MuJoCoResidualEnv

env = SO101MuJoCoResidualEnv()

m = env.model
d = env.data

jid = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert jid >= 0

adr = int(m.jnt_qposadr[jid])

results = []

print("========== B395.2.1 INITIAL CONTACT DIAGNOSIS ==========")

for seed in range(20):

    # 使用与随机环境相同的Gymnasium随机数序列
    obs, _ = env.reset(seed=seed)

    rng = env.np_random

    dx = float(rng.uniform(-5.0, 5.0))
    dy = float(rng.uniform(-5.0, 5.0))

    d.qpos[adr] += dx / 1000.0
    d.qpos[adr + 1] += dy / 1000.0

    mujoco.mj_forward(m, d)

    fixed, moving, table, unexpected = (
        env._contact_state()
    )

    clearance = env._clearance_mm()

    contacts = []

    for i in range(d.ncon):

        c = d.contact[i]

        if c.dist > 0:
            continue

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        n1 = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            g1,
        ) or str(g1)

        n2 = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            g2,
        ) or str(g2)

        force = np.zeros(6, dtype=np.float64)

        mujoco.mj_contactForce(
            m,
            d,
            i,
            force,
        )

        contacts.append({
            "geom1": n1,
            "geom2": n2,
            "distance_mm": float(c.dist * 1000),
            "normal_force_N": float(force[0]),
            "involves_object": (
                env.object_geom in (g1, g2)
            ),
        })

    safe = (
        fixed == 0
        and moving == 0
        and unexpected == 0
        and clearance >= -0.5
    )

    row = {
        "seed": seed,
        "dx_mm": dx,
        "dy_mm": dy,
        "clearance_mm": clearance,
        "fixed": fixed,
        "moving": moving,
        "table": table,
        "unexpected": unexpected,
        "safe": safe,
        "contacts": contacts,
    }

    results.append(row)

    print()
    print(
        f"SEED={seed:02d}",
        f"DX={dx:+.4f}",
        f"DY={dy:+.4f}",
        f"CLEARANCE={clearance:+.4f}",
        f"FIXED={fixed}",
        f"MOVING={moving}",
        f"TABLE={table}",
        f"UNEXPECTED={unexpected}",
        "PASS" if safe else "FAIL",
    )

    if not safe:
        for c in contacts:
            print(
                "  CONTACT:",
                c["geom1"],
                "<->",
                c["geom2"],
                "DIST_MM=",
                round(c["distance_mm"], 5),
                "FORCE_N=",
                round(c["normal_force_N"], 5),
            )

output = (
    ROOT
    / "outputs/b395_mujoco/b395_2_random_reset"
    / "B395_2_1_CONTACT_DIAGNOSIS.json"
)

output.write_text(
    json.dumps(
        {
            "stage": "B395.2.1",
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

passed = sum(r["safe"] for r in results)

print()
print("========== B395.2.1 SUMMARY ==========")
print("TOTAL:", len(results))
print("PASS:", passed)
print("FAIL:", len(results) - passed)
print("RESULT_FILE:", output)
print("SOURCE_MODIFIED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.2.1 COMPLETE")

env.close()
