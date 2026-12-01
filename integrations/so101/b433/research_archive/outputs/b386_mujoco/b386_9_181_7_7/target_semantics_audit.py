import ast
import json
import hashlib
import mujoco
import xml.etree.ElementTree as ET

from pathlib import Path

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCES = {
    "ORIGINAL_REWARD": Path(
        "outputs/b386_mujoco/b386_reward_env.py"
    ),
    "SIM_ENV": Path(
        "outputs/b386_mujoco/b386_9_97/so101_mujoco_env.py"
    ),
    "REWARD_V3": Path(
        "outputs/b386_mujoco/b386_9_181_3/reward_v3.py"
    ),
}

OUT = Path(
    "outputs/b386_mujoco/b386_9_181_7_7/"
    "target_semantics_audit.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")

# 1. Compiled target-site metadata
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

sid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_SITE, "b386_target"
)

assert sid >= 0

body_id = int(model.site_bodyid[sid])
body_name = mujoco.mj_id2name(
    model, mujoco.mjtObj.mjOBJ_BODY, body_id
)

target_info = {
    "site_id": int(sid),
    "body_id": body_id,
    "body_name": body_name,
    "local_position": model.site_pos[sid].tolist(),
    "world_position": data.site_xpos[sid].tolist(),
    "site_size": model.site_size[sid].tolist(),
}

print("\n========== COMPILED TARGET ==========")
print(json.dumps(target_info, indent=2))

# 2. Search XML definitions, including included XML files
xml_results = []
visited = set()

def inspect_xml(path):
    path = path.resolve()

    if path in visited or not path.is_file():
        return

    visited.add(path)

    try:
        root = ET.parse(path).getroot()
    except Exception as exc:
        print("XML_PARSE_WARNING:", path, exc)
        return

    def walk(element, body_chain):
        chain = list(body_chain)

        if element.tag == "body":
            chain.append(element.get("name"))

        if element.tag == "site":
            if element.get("name") == "b386_target":
                xml_results.append({
                    "file": str(path),
                    "attributes": element.attrib,
                    "body_chain": chain,
                })

        if element.tag == "include":
            include_path = element.get("file")
            if include_path:
                inspect_xml(path.parent / include_path)

        for child in element:
            walk(child, chain)

    walk(root, [])

inspect_xml(SCENE)

print("\n========== XML TARGET DEFINITIONS ==========")
for item in xml_results:
    print(json.dumps(item, indent=2))

# 3. Inspect original reward and simulation source
source_results = {}

wanted = {
    "ORIGINAL_REWARD": {
        "_state", "reset", "step"
    },
    "SIM_ENV": {
        "_object_xyz", "_observation",
        "_contacts", "reset", "step"
    },
    "REWARD_V3": {
        "reset", "step"
    },
}

print("\n========== REWARD SOURCE AUDIT ==========")

for label, path in SOURCES.items():
    assert path.is_file(), f"MISSING_SOURCE: {path}"

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    methods = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name in wanted[label]:
                segment = ast.get_source_segment(
                    source, node
                )

                methods[node.name] = {
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "source": segment,
                }

    source_results[label] = methods

    print(f"\n--- {label}: {path} ---")

    for name, item in methods.items():
        print(
            f"\nMETHOD {name} "
            f"LINES {item['start_line']}-{item['end_line']}"
        )
        print(item["source"])

report = {
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED_HASH,
    "compiled_target": target_info,
    "xml_target_definitions": xml_results,
    "source_methods": source_results,
    "mj_step_executed": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL VERDICT ==========")
print("TARGET_BODY:", body_name)
print("XML_DEFINITIONS:", len(xml_results))
print("REWARD_SOURCE_AUDIT: COMPLETE")
print("TARGET_SEMANTICS: NEEDS_CONFIRMATION")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_9_181_7_7_COMPLETE")
