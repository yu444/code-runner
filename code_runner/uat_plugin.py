"""pytest plugin for UAT error capture.

Load it from a project's tests/uat/conftest.py with ``pytest_plugins = ["code_runner.uat_plugin"]``.
A console error or an uncaught page exception fails the test; warnings and failed requests are only
logged. Every event is appended as ``<type> <message>`` to .agent_run/uat_errors.log under the folder
pytest was started from.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Page

LOG_REL = Path(".agent_run") / "uat_errors.log"
RESOURCE_PREFIX = "Failed to load resource:"
RECORDER_KEY: pytest.StashKey[Recorder] = pytest.StashKey()


def log_path(config: pytest.Config) -> Path:
    """The log file under the folder pytest was started from."""
    return Path(config.invocation_params.dir) / LOG_REL


def event_line(kind: str, text: str) -> str:
    """One log line: newlines in text become spaces, trailing whitespace stripped."""
    flat = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return f"{kind} {flat}".rstrip()


def is_failure(kind: str, text: str) -> bool:
    """pageerror and console error fail the test, except Chromium's failed-resource reports."""
    if kind == "pageerror":
        return True
    return kind == "error" and not text.startswith(RESOURCE_PREFIX)


class Recorder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.failures: list[str] = []

    def add(self, kind: str, text: str) -> None:
        line = event_line(kind, text)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        if is_failure(kind, text):
            self.failures.append(line)

    def on_console(self, msg) -> None:
        if msg.type in ("error", "warning"):
            self.add(msg.type, msg.text)

    def on_pageerror(self, error) -> None:
        self.add("pageerror", error.message)

    def on_requestfailed(self, request) -> None:
        self.add("requestfailed", f"{request.url} {request.failure}")


@pytest.fixture
def page(context, request) -> Iterator[Page]:
    """Overrides pytest-playwright's page: records browser events for the test."""
    rec = Recorder(log_path(request.config))
    request.node.stash[RECORDER_KEY] = rec
    pg = context.new_page()
    pg.on("console", rec.on_console)
    pg.on("pageerror", rec.on_pageerror)
    pg.on("requestfailed", rec.on_requestfailed)
    yield pg
    pg.close()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Fail the test (call phase) when its page recorded browser errors."""
    result = yield
    rec = item.stash.get(RECORDER_KEY, None)
    if rec is not None and rec.failures:
        pytest.fail("browser errors:\n" + "\n".join(rec.failures), pytrace=False)
    return result
