"""TC-161 (script part): code-runner.cmd starts the program from any folder."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "code-runner.cmd"
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="code-runner.cmd is a Windows script")


@pytest.fixture
def script(tmp_path):
    """A copy of the script and the program in a folder whose name needs quoting."""
    app = tmp_path / "my app (x86) & co"
    programs = app / ".venv" / "Scripts"
    programs.mkdir(parents=True)
    shutil.copy(Path(sys.executable).parent / "code-runner.exe", programs)
    return shutil.copy(SCRIPT, app)


def run_script(script, tmp_path, *argv):
    """Run the script from a plain folder under tmp_path; return (that folder, result)."""
    cwd = tmp_path / "plain"
    cwd.mkdir(exist_ok=True)
    env = {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1", "PYTHONIOENCODING": "utf-8",
           "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    # The timeout is only a guard against a hang.
    result = subprocess.run([str(script), *argv], cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                            encoding="utf-8", timeout=120, check=False)
    return cwd, result


def test_tc161_script_text():
    """TC-161 the script holds exactly the two lines that start the program next to it."""
    lines = [ln for ln in SCRIPT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines == ["@echo off", r'"%~dp0.venv\Scripts\code-runner.exe" %*']


@windows_only
def test_tc161_script_runs(script, tmp_path):
    """TC-161 the script passes its arguments and the exit code, from another folder."""
    _cwd, r = run_script(script, tmp_path, "run", "--spec", "no such & file.md", "--skip-uat")
    assert r.returncode == 2
    assert r.stderr == "error: spec file not found: no such & file.md\n"
    _cwd, r = run_script(script, tmp_path, "--help")
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("usage: code-runner")


@windows_only
def test_tc161_script_keeps_folder(script, tmp_path):
    """TC-161 the program runs in the folder the user is in, not in the folder of the script."""
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "s.md").write_text("task\n", encoding="utf-8")
    cwd, r = run_script(script, tmp_path, "run", "--spec", "s.md", "--skip-uat")
    assert r.returncode == 2
    assert r.stderr == f"error: not a git repository: {cwd}\n"
