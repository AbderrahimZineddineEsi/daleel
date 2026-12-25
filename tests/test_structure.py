"""The parts must stay separable: the search has to work in a program that has no web page."""
import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "daleel"
ENGINE_FILES = [p for p in PACKAGE.rglob("*.py") if "web" not in p.parts and p.name != "cli.py"]


def imported(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out |= {node.module or "", *(f"{node.module or ''}.{a.name}" for a in node.names)}
    return out


@pytest.mark.parametrize("path", ENGINE_FILES, ids=lambda p: p.relative_to(PACKAGE).as_posix())
def test_the_engine_does_not_need_the_page(path):
    assert not [m for m in imported(path) if m.split(".")[0] in ("gradio", "web", "cli")]


@pytest.mark.parametrize("name", ["rewrite", "judge", "consensus", "summary"])
def test_a_stage_does_not_need_another_stage(name):
    others = {"rewrite", "judge", "consensus", "summary"} - {name}
    assert not [m for m in imported(PACKAGE / "stages" / f"{name}.py") if m.split(".")[0] in others]
