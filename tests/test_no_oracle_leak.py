"""Mechanical proof that the evaluation is not circular (plan.md §11, §14).

The simulator holds a hidden ground-truth outcome model. `agent/` must never
read it — directly or transitively. This test is small and does a lot of work:
it is the reason "our agent beats baseline" measures the agent and not the
simulator. Put it on a slide.
"""

from __future__ import annotations

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN_MODULES = {"sim.oracle", "sim.generator", "sim.backpressure"}
FORBIDDEN_PREFIXES = ("sim.oracle", "sim.generator", "sim.backpressure")

#: Packages the agent is allowed to import from. `sim` is NOT one of them:
#: the agent talks to the world only through the DB and the executor interface.
AGENT_PACKAGE = REPO / "agent"


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import, cannot escape the package
                continue
            mod = node.module or ""
            found.add(mod)
            found.update(f"{mod}.{a.name}" for a in node.names)
    return found


def _agent_files() -> list[pathlib.Path]:
    return sorted(p for p in AGENT_PACKAGE.rglob("*.py"))


def test_agent_package_exists():
    assert AGENT_PACKAGE.is_dir()


def test_agent_never_imports_the_hidden_oracle():
    offenders = []
    for path in _agent_files():
        for mod in _imported_modules(path):
            if mod in FORBIDDEN_MODULES or mod.startswith(FORBIDDEN_PREFIXES):
                offenders.append(f"{path.relative_to(REPO)} imports {mod}")
    assert not offenders, "agent/ must not import the hidden ground-truth model: " + "; ".join(
        offenders
    )


def test_agent_never_imports_sim_at_all():
    """Stronger form: the agent has no compile-time knowledge of the world."""
    offenders = []
    for path in _agent_files():
        for mod in _imported_modules(path):
            if mod == "sim" or mod.startswith("sim."):
                offenders.append(f"{path.relative_to(REPO)} imports {mod}")
    assert not offenders, offenders


def test_no_agent_file_mentions_oracle_symbols():
    """Belt and braces: catches importlib / getattr smuggling."""
    needles = ("p_true", "P_true", "hidden_state", "oracle")
    offenders = []
    for path in _agent_files():
        text = path.read_text()
        for needle in needles:
            for lineno, line in enumerate(text.splitlines(), 1):
                if needle in line and not line.lstrip().startswith("#"):
                    offenders.append(f"{path.relative_to(REPO)}:{lineno} -> {needle}")
    assert not offenders, offenders
