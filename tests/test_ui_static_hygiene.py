"""The web workspace is offline, CSP-clean and free of surfaces inherited from other domains."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from conftest import ROOT

from metafax_agent.web.app import CSP

PACKAGE = ROOT / "metafax_agent"
STATIC = PACKAGE / "static"
OWN = [p for p in STATIC.rglob("*") if p.is_file() and "vendor" not in p.parts]
TEXT = [p for p in OWN if p.suffix in (".html", ".css", ".js", ".svg")]
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
FORBIDDEN = re.compile(
    r"biofax|artifax|shbt|metabolic|sbml|chassis|PATHWAY_DOSSIER|METABOLIC_SPEC|auto[_-]?fill|ecoli|hybrid[- ]?bio|"
    r"NOT COMPILED", re.I)
# The frozen verifier core imports its upstream package name; the bridge that supplies it must spell it.
PROVENANCE_EXEMPT = {"frozen_bridge.py", "FROZEN_CORE.lock"}


def _js() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in STATIC.glob("*.js")}


def test_policy_is_strict_and_local():
    assert "unsafe-" not in CSP and "http" not in CSP
    for directive in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "connect-src 'self'",
                      "object-src 'none'", "frame-ancestors 'none'"):
        assert directive in CSP


def test_no_external_urls_in_own_assets():
    for path in TEXT:
        for url in re.findall(r"(?:https?:)?//[\w.-]+\.\w{2,}[^\s\"')<]*", path.read_text(encoding="utf-8")):
            assert url.startswith("http://www.w3.org/"), f"{path.name} references {url}"
    css = (STATIC / "vendor" / "katex" / "katex.min.css").read_text(encoding="utf-8")
    assert "url(http" not in css and "@import" not in css


def test_html_has_no_inline_script_handler_or_style():
    for tag, body in re.findall(r"<script([^>]*)>(.*?)</script>", HTML, re.S):
        assert 'src="/' in tag and not body.strip()
    assert not re.search(r"<style\b", HTML)
    assert not re.search(r"<[^>]+\son\w+\s*=", HTML)
    assert not re.search(r"<[^>]+\sstyle\s*=", HTML)


def test_scripts_never_write_style_attributes_or_evaluate_text():
    inner_html = 0
    for name, source in _js().items():
        assert not re.search(r"setAttribute\(\s*[\"']style|style\s*=\s*[\"'`\\]|cssText|\beval\(|new Function|document\.write",
                             source), name
        assert not re.search(r"\.on[a-z]+\s*=", source), name
        inner_html += len(re.findall(r"\binnerHTML\b\s*=|insertAdjacentHTML|outerHTML", source))
    assert inner_html == 1, "the only HTML sink is the escaped markdown renderer"


def test_every_referenced_element_id_exists():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    assert len(ids) == len(set(ids))
    for name, source in _js().items():
        missing = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', source)) - set(ids)
        assert not missing, f"{name} uses ids that index.html does not define: {missing}"
    for tab in re.findall(r'data-tab="(\w+)"', HTML):
        assert f"panel-{tab}" in ids


def test_no_inherited_or_unbacked_surface():
    files = TEXT + [p for p in PACKAGE.rglob("*") if p.suffix in (".py", ".json", ".toml", ".lock")
                    and not {"hypo_verify", "static", "target", "__pycache__"} & set(p.parts)
                    and p.name not in PROVENANCE_EXEMPT]
    for path in files:
        found = FORBIDDEN.search(path.read_text(encoding="utf-8", errors="replace"))
        assert found is None, f"{path.relative_to(ROOT)} contains {found.group(0)!r}"


def test_vendored_assets_match_their_checksums():
    vendor = STATIC / "vendor"
    rows = [line.split(maxsplit=1) for line in (vendor / "CHECKSUMS.sha256").read_text().splitlines() if line.strip()]
    assert rows
    for digest, name in rows:
        assert hashlib.sha256((vendor / name.lstrip("*")).read_bytes()).hexdigest() == digest, name


def test_brand_assets_and_tab_icon():
    assert not [p for p in STATIC.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")]
    for name in ("metafax-emblem.svg", "favicon.svg", "favicon-32x32.png", "favicon.ico"):
        assert (STATIC / name).stat().st_size > 0
    assert 'href="/favicon.svg"' in HTML and 'content="#090C13"' in HTML and 'src="/metafax-emblem.svg"' in HTML
    assert "<svg" in Path(STATIC / "metafax-emblem.svg").read_text(encoding="utf-8")


def test_every_static_file_is_declared_as_package_data():
    declared = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    globs = re.findall(r'"(static/[^"]*)"', declared)
    for path in STATIC.rglob("*"):
        if path.is_file():
            relative = path.relative_to(PACKAGE).as_posix()
            assert any(Path(relative).parent == Path(g).parent for g in globs), f"{relative} would not be installed"
