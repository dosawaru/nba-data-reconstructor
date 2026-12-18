"""Stdlib-only architecture, boundary, and dependency checks for src/."""

import ast
from pathlib import Path
import re
import sys
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
CORE_DIR = SRC_DIR / "core"
ML_DIR = SRC_DIR / "ml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
STDLIB_MODULES = sys.stdlib_module_names

ALLOWED_ML_THIRD_PARTY = {"numpy", "pandas", "sklearn"}
LEGACY_IMPORT_PREFIXES = ("config", "src.etl", "src.parser", "src.models", "src.scripts")
TOP_LEVEL_FORBIDDEN_CALLS = {
    "load_dotenv": "call src.io.config.Settings.from_env() inside a function",
    "create_engine": "call src.io.db.make_engine() inside a function",
    "install_cache": "use requests_cache.CachedSession inside src.io.nba_client.NBAPlayByPlayClient",
}
ANYWHERE_FORBIDDEN_CALLS = {
    "install_cache": "use requests_cache.CachedSession instead of global requests_cache.install_cache",
}
IMPORT_TO_DIST = {
    "dotenv": "python-dotenv",
    "nba_api": "nba-api",
    "psycopg2": "psycopg2-binary",
    "requests_cache": "requests-cache",
    "sklearn": "scikit-learn",
}
# Existing substring check tracked in tests/core/test_known_bugs.py (Missi FT bug).
MISS_SUBSTRING_ALLOWLIST = {"src/core/stints.py"}
REQ_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def _imports_in_tree(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append(node.module)
    return found


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _declared_distributions(pyproject_text: str) -> set[str]:
    data = tomllib.loads(pyproject_text)
    project = data.get("project", {})
    raw_specs = list(project.get("dependencies", []))
    for extras in project.get("optional-dependencies", {}).values():
        raw_specs.extend(extras)
    dists: set[str] = set()
    for spec in raw_specs:
        match = REQ_NAME_RE.match(spec.strip())
        if match:
            dists.add(match.group(0).lower().replace("_", "-"))
    return dists


def check_source(rel_path: str, source: str) -> list[str]:
    """Check one Python source file against repo boundary and side-effect rules."""
    violations: list[str] = []
    norm = rel_path.replace("\\", "/")
    tree = ast.parse(source, filename=norm)
    imports = _imports_in_tree(tree)

    if norm.startswith("src/core/"):
        for mod in imports:
            top = mod.split(".", 1)[0]
            if mod == "src.core" or mod.startswith("src.core.") or top in STDLIB_MODULES:
                continue
            violations.append(
                f"{norm}: forbidden import '{mod}' in src/core/ (move side effects to src/io/ or modeling to src/ml/)"
            )

    if norm.startswith("src/ml/"):
        for mod in imports:
            top = mod.split(".", 1)[0]
            if (
                mod == "src.core"
                or mod.startswith("src.core.")
                or mod == "src.ml"
                or mod.startswith("src.ml.")
                or top in STDLIB_MODULES
                or top in ALLOWED_ML_THIRD_PARTY
            ):
                continue
            violations.append(
                f"{norm}: forbidden import '{mod}' in src/ml/ (keep DB and disk I/O in src/io/ and wire in src/cli.py)"
            )

    for mod in imports:
        for prefix in LEGACY_IMPORT_PREFIXES:
            if mod == prefix or mod.startswith(prefix + "."):
                violations.append(
                    f"{norm}: removed legacy import '{mod}' (import from src.core, src.io, src.ml, or src.api)"
                )

    for stmt in tree.body:
        if isinstance(stmt, ast.If):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name in TOP_LEVEL_FORBIDDEN_CALLS:
                    violations.append(
                        f"{norm}:{node.lineno}: top-level call '{name}()' ({TOP_LEVEL_FORBIDDEN_CALLS[name]})"
                    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ANYWHERE_FORBIDDEN_CALLS:
                violations.append(
                    f"{norm}:{node.lineno}: forbidden call '{name}()' ({ANYWHERE_FORBIDDEN_CALLS[name]})"
                )
        elif isinstance(node, ast.FunctionDef) and node.name == "canonical_lineup_key":
            if norm != "src/core/types.py":
                violations.append(
                    f"{norm}:{node.lineno}: duplicate canonical_lineup_key (import from src.core.types)"
                )
        elif isinstance(node, ast.Compare) and norm not in MISS_SUBSTRING_ALLOWLIST:
            if (
                isinstance(node.left, ast.Constant)
                and node.left.value == "miss"
                and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops)
            ):
                violations.append(
                    f"{norm}:{node.lineno}: unanchored '\"miss\" in' check matches surnames like Missi (use an anchored prefix or word-boundary regex)"
                )

    return violations


def check_declared_dependencies(sources: dict[str, str], pyproject_text: str) -> list[str]:
    declared = _declared_distributions(pyproject_text)
    violations: list[str] = []
    for rel_path, source in sorted(sources.items()):
        tree = ast.parse(source, filename=rel_path)
        for mod in _imports_in_tree(tree):
            top = mod.split(".", 1)[0]
            if top in STDLIB_MODULES or top == "src":
                continue
            dist = IMPORT_TO_DIST.get(top, top).lower().replace("_", "-")
            if dist not in declared:
                violations.append(
                    f"{rel_path}: third-party import '{top}' (package '{dist}') is missing from pyproject.toml"
                )
    return sorted(set(violations))


def _all_src_sources() -> dict[str, str]:
    return {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/"): p.read_text(encoding="utf-8")
        for p in sorted(SRC_DIR.rglob("*.py"))
    }


class TestArchitecture(unittest.TestCase):
    def test_boundary_and_side_effect_rules(self) -> None:
        violations: list[str] = []
        for rel_path, source in _all_src_sources().items():
            violations.extend(check_source(rel_path, source))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_all_src_imports_declared_in_pyproject(self) -> None:
        violations = check_declared_dependencies(
            _all_src_sources(),
            PYPROJECT_PATH.read_text(encoding="utf-8"),
        )
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
