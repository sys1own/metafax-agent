"""CI gate: the 6-layer import DAG (imports only go to the same layer or downward)."""

from __future__ import annotations

import ast
from pathlib import Path

from conftest import ROOT

PKG_ROOT = ROOT / "metafax_agent"

PACKAGE_LAYER: dict[str, int] = {
    "schemas": 0,
    "storage": 0,
    "sandbox": 1,
    "data_packs": 1,
    "hypo_verify": 2,
    "composition": 2,
    "sim": 2,
    "consistency": 2,
    "governance": 3,
    "control": 4,
    "docs_writer": 5,
    "service": 5,
    "web": 5,
    "cli": 5,
}


def _subpackage(py_file: Path) -> str | None:
    parts = py_file.relative_to(PKG_ROOT).parts
    if len(parts) == 1:
        return None if parts[0] == "__init__.py" else parts[0].removesuffix(".py")
    return parts[0]


def _imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{py_file}: relative imports are not allowed"
            if node.module == "metafax_agent":
                out += [f"metafax_agent.{a.name}" for a in node.names]
            elif node.module:
                out.append(node.module)
    return [name.split(".")[1] for name in out if name.startswith("metafax_agent.")]


def test_every_subpackage_has_a_layer() -> None:
    found = {_subpackage(p) for p in PKG_ROOT.rglob("*.py")} - {None}
    assert found <= set(PACKAGE_LAYER), f"unassigned subpackages: {found - set(PACKAGE_LAYER)}"


def test_import_dag_is_acyclic_and_downward() -> None:
    violations: list[str] = []
    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        src = _subpackage(py_file)
        if src is None:
            continue
        for dst in _imports(py_file):
            if PACKAGE_LAYER.get(dst, 0) > PACKAGE_LAYER[src]:
                violations.append(f"{py_file.relative_to(ROOT)} ({src}) imports upward: {dst}")
    assert not violations, "\n".join(violations)
