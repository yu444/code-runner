"""E2E smoke test: the installed console script loads from outside the repo."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _console_script() -> str:
    directory = Path(sys.executable).parent
    for name in ("code-runner.exe", "code-runner"):
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which("code-runner")
    assert found, "code-runner console script is not installed"
    return found


def test_console_script_loads(tmp_path):
    env = dict(os.environ, FORCE_COLOR="0", NO_COLOR="1")
    result = subprocess.run(
        [_console_script(), "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()
    assert "code-runner" in result.stdout
