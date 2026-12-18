"""AST purity gate: src/core/ may import only stdlib modules and src.core.*."""

import ast
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "src" / "core"
STDLIB_MODULES = sys.stdlib_module_names


def _imported_roots(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                continue
            if node.module:
                imports.append(node.module)
    return imports


class TestCorePurity(unittest.TestCase):
    def test_core_imports_only_stdlib_and_core(self) -> None:
        violations: list[str] = []
        for py_file in sorted(CORE_DIR.rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT)
            for mod in _imported_roots(py_file):
                if mod == "src.core" or mod.startswith("src.core."):
                    continue
                top = mod.split(".", 1)[0]
                if top in STDLIB_MODULES:
                    continue
                violations.append(f"{rel}: forbidden import '{mod}'")
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
