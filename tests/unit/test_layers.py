"""The package's layers: a module imports only from its own layer and the ones before it
(docs/development.md, "Code layout"). Checked on the source, imports inside functions included."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "erl"
LAYERS = ["config", "route", "simulator", "env", "agent", "evaluation", "analysis", "plotting", "cli"]


def erl_imports(path: Path) -> set[str]:
    """The erl sub-packages a module imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        for name in names:
            parts = name.split(".")
            if parts[0] == "erl" and len(parts) > 1:
                found.add(parts[1])
    return found


@pytest.mark.parametrize("layer", LAYERS)
def test_a_layer_imports_only_the_layers_before_it(layer):
    allowed = set(LAYERS[: LAYERS.index(layer) + 1])
    bad = {
        str(path.relative_to(SRC)): sorted(erl_imports(path) - allowed)
        for path in (SRC / layer).rglob("*.py")
        if erl_imports(path) - allowed
    }
    assert not bad, bad
