"""Verify importing src.io and src.api causes zero side effects without DATABASE_URL."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_IO_DEPS = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("sqlalchemy", "requests_cache", "nba_api", "dotenv", "fastapi", "joblib")
)


class TestImportSafety(unittest.TestCase):
    @unittest.skipUnless(HAS_IO_DEPS, "Optional I/O and API packages are not installed")
    def test_io_and_api_imports_create_no_files_and_do_not_require_db(self) -> None:
        env = dict(os.environ)
        env["DATABASE_URL"] = ""
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import src.io.config, src.io.db, src.io.nba_client, src.io.artifacts, src.api.main; "
            "print('OK')"
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            created = sorted(p.name for p in Path(tmp).iterdir())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "OK")
        self.assertEqual(created, [], f"Import created unexpected files: {created}")


if __name__ == "__main__":
    unittest.main()
