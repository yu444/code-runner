"""UAT of UC-05 pytest plugin: console errors and page exceptions fail tests, warnings are logged."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from tests.support.repo_factory import make_repo

APP_SERVER = Path(__file__).resolve().parents[1] / "support" / "app_server.py"

TC58_PAGE = """import os


def test_console(page):
    page.goto(os.environ["UAT_BASE_URL"] + "/console-error")
"""

TC59_PAGE = """import os


def test_throw(page):
    page.goto(os.environ["UAT_BASE_URL"] + "/throw")


def test_warn_and_failed_request(page):
    page.goto(os.environ["UAT_BASE_URL"] + "/warn-and-fail")
    page.wait_for_load_state("load")
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_health(port: int, timeout: float = 10.0) -> int | None:
    """Poll /health, treating connection errors as not ready yet (P-066)."""
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    status = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                status = r.status
                if status == 200:
                    return status
        except OSError:
            time.sleep(0.1)
    return status


def _run_inner(tmp_path: Path, page_source: str):
    """Run the inner pytest suite in a temp repo against its own app server."""
    repo = make_repo(tmp_path / "repo")
    (repo / ".agent_run").mkdir()
    uat_dir = repo / "tests" / "uat"
    uat_dir.mkdir(parents=True, exist_ok=True)
    (uat_dir / "conftest.py").write_text(
        'pytest_plugins = ["code_runner.uat_plugin"]\n', encoding="utf-8", newline="\n"
    )
    (uat_dir / "test_page.py").write_text(page_source, encoding="utf-8", newline="\n")

    port = _free_port()
    server_env = {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}
    proc = subprocess.Popen(
        [sys.executable, str(APP_SERVER), str(port)],
        cwd=repo,
        env=server_env,
    )
    xml = tmp_path / "r.xml"
    try:
        assert _wait_health(port) == 200, "app server did not answer /health with 200"
        env = dict(os.environ)
        env.pop("PYTEST_ADDOPTS", None)
        env.update(
            {
                "FORCE_COLOR": "0",
                "NO_COLOR": "1",
                "UAT_BASE_URL": f"http://127.0.0.1:{port}",
            }
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/uat",
                "-q",
                "-p",
                "no:cacheprovider",
                "--junitxml",
                str(xml),
            ],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    assert proc.poll() is not None, "app server process is still alive"
    return repo, result, xml


def _testcase(xml: Path, base: str) -> ET.Element:
    root = ET.parse(xml).getroot()
    matches = [
        tc for tc in root.iter("testcase") if tc.get("name", "").split("[", 1)[0] == base
    ]
    names = [tc.get("name") for tc in root.iter("testcase")]
    assert len(matches) == 1, f"expected one junit testcase named {base}, got {names}"
    return matches[0]


def _log_lines(repo: Path) -> list[str]:
    log = repo / ".agent_run" / "uat_errors.log"
    assert log.exists(), "uat_errors.log was not created"
    return log.read_text(encoding="utf-8").splitlines()


def test_tc58_console_error_fails_and_is_logged(tmp_path):
    """TC-58 console error fails the test and is appended to .agent_run/uat_errors.log."""
    repo, result, xml = _run_inner(tmp_path, TC58_PAGE)
    assert result.returncode == 1, (
        f"exit code {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    tc = _testcase(xml, "test_console")
    failure = tc.find("failure")
    assert failure is not None, ET.tostring(tc, encoding="unicode")
    assert tc.find("error") is None, ET.tostring(tc, encoding="unicode")
    assert "error x" in (failure.get("message", "") + (failure.text or "")), (
        ET.tostring(failure, encoding="unicode")
    )
    lines = _log_lines(repo)
    assert "error x" in lines, lines
    assert not (repo / "tests" / "uat" / ".agent_run").exists(), (
        "log was written under tests/uat instead of the pytest invocation folder"
    )


def test_tc59_pageerror_fails_warning_and_failed_request_only_logged(tmp_path):
    """TC-59 page exception fails; warning and failed request are logged only."""
    repo, result, xml = _run_inner(tmp_path, TC59_PAGE)
    assert result.returncode == 1, (
        f"exit code {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    throw = _testcase(xml, "test_throw")
    failure = throw.find("failure")
    assert failure is not None, ET.tostring(throw, encoding="unicode")
    message = failure.get("message", "") + (failure.text or "")
    assert "pageerror" in message and "boom" in message, message

    warn = _testcase(xml, "test_warn_and_failed_request")
    for child in ("failure", "error", "skipped"):
        assert warn.find(child) is None, ET.tostring(warn, encoding="unicode")

    lines = _log_lines(repo)
    assert any(line.startswith("pageerror ") and "boom" in line for line in lines), lines
    assert "warning w1" in lines, lines
    assert any(
        line.startswith("requestfailed http://127.0.0.1:1/missing.png") for line in lines
    ), lines
