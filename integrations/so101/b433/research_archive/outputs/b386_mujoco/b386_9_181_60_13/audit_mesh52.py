from pathlib import Path
import hashlib
import json
import mujoco

BASE = Path("outputs/b386_mujoco")
SCENE = BASE / "b386_9_84/scene_v15_shifted_wall/scene_b386_act70_visual_v15_shifted_wall.xml"

TARGET = "moving_jaw_so101_gripper_part0_v1.stl"
RESULT = {}

print("========== B386.9.181.60.13 ==========")
print("MUJOCO:", mujoco.__version__)

print("\n========== 1. STL HASH COMPARISON ==========")

files = sorted(BASE.rglob(TARGET))
hashes = {}

for p in files:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    hashes[str(p)] = h
    print("FILE:", p)
    print("SIZE:", p.stat().st_size)
    print("SHA256:", h)

print("UNIQUE_HASHES:", len(set(hashes.values())))

print("\n========== 2. COMPILE ORIGINAL SCENE ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))

print("NGEOM:", model.ngeom)
print("NMESH:", model.nmesh)

mesh_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_MESH,
    "moving_jaw_so101_gripper_part0_v1"
)

print("TARGET_MESH_ID:", mesh_id)

if mesh_id < 0:
    print("ERROR: TARGET MESH NAME NOT FOUND")
else:
    print("VERTICES:", model.mesh_vertnum[mesh_id])
    print("FACES:", model.mesh_facenum[mesh_id])

print("\n========== 3. GEOMETRY 52 ==========")

gid = 52

body_id = int(model.geom_bodyid[gid])
data_id = int(model.geom_dataid[gid])

print("GEOM_ID:", gid)
print("GEOM_NAME:", mujoco.mj_id2name(
    model, mujoco.mjtObj.mjOBJ_GEOM, gid
))
print("BODY_ID:", body_id)
print("BODY_NAME:", mujoco.mj_id2name(
    model, mujoco.mjtObj.mjOBJ_BODY, body_id
))
print("GEOM_TYPE:", int(model.geom_type[gid]))
print("MESH_DATA_ID:", data_id)
print("EXPECTED_MESH_ID:", mesh_id)
print("CONTYPЕ:", int(model.geom_contype[gid]))
print("CONAFFINITY:", int(model.geom_conaffinity[gid]))
print("GROUP:", int(model.geom_group[gid]))

print("\n========== 4. ALL GEOMETRIES USING TARGET MESH ==========")

uses = []

for i in range(model.ngeom):
    if int(model.geom_dataid[i]) == data_id and int(model.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, i
        )
        body = int(model.geom_bodyid[i])
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, body
        )

        record = {
            "geom_id": i,
            "geom_name": name,
            "body_id": body,
            "body_name": body_name,
            "contype": int(model.geom_contype[i]),
            "conaffinity": int(model.geom_conaffinity[i]),
            "group": int(model.geom_group[i]),
        }

        uses.append(record)
        print(record)

print("\n========== 5. ALL GEOMETRIES ON SAME BODY ==========")

same_body = []

for i in range(model.ngeom):
    if int(model.geom_bodyid[i]) == body_id:
        record = {
            "geom_id": i,
            "name": mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, i
            ),
            "type": int(model.geom_type[i]),
            "data_id": int(model.geom_dataid[i]),
            "contype": int(model.geom_contype[i]),
            "conaffinity": int(model.geom_conaffinity[i]),
            "group": int(model.geom_group[i]),
        }
        same_body.append(record)
        print(record)

RESULT = {
    "mujoco_version": mujoco.__version__,
    "mesh_hashes": hashes,
    "unique_hashes": len(set(hashes.values())),
    "mesh_id": mesh_id,
    "geom52_mesh_data_id": data_id,
    "geom52_maps_to_target": mesh_id == data_id,
    "mesh_uses": uses,
    "same_body_geometries": same_body,
}

out = Path(
    "outputs/b386_mujoco/b386_9_181_60_13/"
    "mesh52_audit.json"
)

out.write_text(json.dumps(
    RESULT, indent=2, ensure_ascii=False
))

print("\n========== FINAL VERDICT ==========")
print("MESH_FILE_FOUND:", bool(files))
print("MESH_MAPPING_PASS:", mesh_id == data_id)
print("UNIQUE_HASHES:", RESULT["unique_hashes"])
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE:", __import__("os").environ.get("ACTIVE_SCALE"))
print("REPORT:", out)
print("B386_9_181_60_13_COMPLETE")
