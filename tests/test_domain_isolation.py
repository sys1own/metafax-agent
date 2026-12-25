"""CI gate: no dynamic execution, no biological/metabolic or excluded physics modules.

hypo_verify/ is byte-locked (see test_frozen_core.py) and keeps its upstream names, so the identifier
ban skips it; the dynamic-execution ban still covers it. composition/frozen_bridge.py registers temporary
import aliases for the frozen core as string literals, which is not an import of the legacy package.
"""

from __future__ import annotations

import ast
from pathlib import Path

from conftest import ROOT

PKG_ROOT = ROOT / "metafax_agent"

FORBIDDEN_CALLS = {"eval", "exec", "sympify"}
FORBIDDEN_TOKENS = (
    "biofax",
    "ecoli_iml1515",
    "metabolic",
    "rdkit_worker",
    "sbml_l3",
    "gem_wiring",
    "shbt",
    "implicitmidpoint",
    "hypersonic",
    "aerospace",
    "extensions",
)


def _py_files() -> list[Path]:
    return sorted(PKG_ROOT.rglob("*.py"))


def _identifiers(tree: ast.AST) -> list[str]:
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out += [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Name):
            out.append(node.id)
        elif isinstance(node, ast.Attribute):
            out.append(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.append(node.name)
    return out


def test_zero_in_process_eval_exec_sympify() -> None:
    hits: list[str] = []
    for py_file in _py_files():
        for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
                if name in FORBIDDEN_CALLS:
                    hits.append(f"{py_file.relative_to(ROOT)}:{node.lineno} calls {name}()")
    assert not hits, "\n".join(hits)


def test_no_legacy_or_excluded_modules() -> None:
    hits: list[str] = []
    for path in PKG_ROOT.rglob("*"):
        rel = path.relative_to(PKG_ROOT).as_posix().lower()
        if "__pycache__" in rel or rel.startswith("hypo_verify"):
            continue
        hits += [f"path {rel} matches '{t}'" for t in FORBIDDEN_TOKENS if t in rel]
    for py_file in _py_files():
        if "hypo_verify" in py_file.parts:
            continue
        for ident in _identifiers(ast.parse(py_file.read_text(encoding="utf-8"))):
            hits += [f"{py_file.relative_to(ROOT)}: identifier {ident}" for t in FORBIDDEN_TOKENS if t in ident.lower()]
    assert not hits, "\n".join(sorted(set(hits)))
