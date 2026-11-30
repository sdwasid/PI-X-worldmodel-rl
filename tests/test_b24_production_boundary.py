import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GATE = ROOT / "src/so101_residual/first_enable_gate.py"
ENTRY = ROOT / "src/so101_residual/b16_offline_entry.py"
CANDIDATE = (
    ROOT
    / "outputs/safety_diagnostics"
    / "B21_PRODUCTION_WRAPPER_NO_INNER_20261030.py"
)


def parse(path):
    assert path.is_file(), f"Missing source: {path}"
    return ast.parse(path.read_text(encoding="utf-8"))


def method(tree, name):
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]
    assert len(matches) == 1, f"Expected one {name}, found {len(matches)}"
    return matches[0]


def test_review_gate_is_not_hardware_authorization():
    tree = parse(GATE)
    node = method(tree, "ready_for_review")

    called = {
        n.func.attr
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
    }

    assert "_check_freshness" in called

    forbidden = {
        "connect",
        "configure",
        "setup_motors",
        "enable_torque",
        "send_action",
        "send_action_checked",
    }

    assert not (called & forbidden)


def test_offline_entry_has_no_direct_hardware_calls():
    tree = parse(ENTRY)

    forbidden = {
        "connect",
        "configure",
        "setup_motors",
        "enable_torque",
        "send_action",
        "send_action_checked",
    }

    direct_calls = {
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
    }

    assert not (direct_calls & forbidden)


def test_candidate_rejects_non_mock_robot():
    tree = parse(CANDIDATE)
    node = method(tree, "send_action")
    source = ast.unparse(node)

    assert "_HX30HMOfflineMockRobot" in source
    assert "HARDWARE_DEPLOYMENT_NOT_AUTHORIZED" in source


def test_candidate_explicitly_disclaims_hardware_approval():
    tree = parse(CANDIDATE)
    node = method(tree, "send_action")
    doc = ast.get_docstring(node) or ""

    assert "hardware use NOT approved" in doc
