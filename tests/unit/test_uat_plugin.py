"""Unit tests for code_runner.uat_plugin (no browser: fake event objects)."""

from types import SimpleNamespace

import pytest

from code_runner import uat_plugin
from code_runner.uat_plugin import RECORDER_KEY, Recorder, event_line, is_failure, log_path


def _rec(tmp_path):
    return Recorder(tmp_path / ".agent_run" / "uat_errors.log")


def _text(rec):
    return rec.path.read_text(encoding="utf-8")


def test_event_line_plain():
    assert event_line("error", "x") == "error x"


def test_event_line_flattens_newlines():
    assert event_line("pageerror", "a\r\nb\nc\rd ") == "pageerror a b c d"


def test_is_failure_console_error():
    assert is_failure("error", "x") is True


def test_is_failure_pageerror():
    assert is_failure("pageerror", "boom") is True


def test_is_failure_warning():
    assert is_failure("warning", "w1") is False


def test_is_failure_requestfailed():
    assert is_failure("requestfailed", "http://h/x net::ERR") is False


def test_is_failure_resource_error_not_failing():
    assert is_failure("error", "Failed to load resource: net::ERR_UNSAFE_PORT") is False


def test_is_failure_prefix_only_at_start():
    assert is_failure("error", "oops Failed to load resource: y") is True


def test_is_failure_pageerror_with_resource_prefix_still_fails():
    assert is_failure("pageerror", "Failed to load resource: x") is True


def test_add_multiline_text_stays_one_line(tmp_path):
    rec = _rec(tmp_path)
    rec.add("error", "a\nb")
    assert _text(rec) == "error a b\n"
    assert rec.failures == ["error a b"]


def test_resource_console_error_logged_not_failing(tmp_path):
    rec = _rec(tmp_path)
    rec.on_console(SimpleNamespace(type="error", text="Failed to load resource: net::ERR_UNSAFE_PORT"))
    assert _text(rec) == "error Failed to load resource: net::ERR_UNSAFE_PORT\n"
    assert rec.failures == []


def test_log_path_uses_invocation_dir(tmp_path):
    config = SimpleNamespace(invocation_params=SimpleNamespace(dir=tmp_path), rootpath=tmp_path / "tests" / "uat")
    assert log_path(config) == tmp_path / ".agent_run" / "uat_errors.log"


def test_add_creates_dir_and_appends(tmp_path):
    rec = _rec(tmp_path)
    rec.add("warning", "w1")
    rec.add("error", "x")
    assert (tmp_path / ".agent_run").is_dir()
    assert rec.path.read_bytes() == b"warning w1\nerror x\n"
    assert rec.failures == ["error x"]


def test_add_never_truncates(tmp_path):
    path = tmp_path / "uat_errors.log"
    path.write_text("old\n", encoding="utf-8")
    rec = Recorder(path)
    rec.add("warning", "w")
    assert path.read_text(encoding="utf-8") == "old\nwarning w\n"


def test_add_utf8(tmp_path):
    rec = _rec(tmp_path)
    rec.add("error", "é✓")
    assert "error é✓" in _text(rec)


def test_on_console_error_and_warning(tmp_path):
    rec = _rec(tmp_path)
    rec.on_console(SimpleNamespace(type="error", text="x"))
    rec.on_console(SimpleNamespace(type="warning", text="w1"))
    assert _text(rec) == "error x\nwarning w1\n"
    assert rec.failures == ["error x"]


def test_on_console_ignores_other_types(tmp_path):
    rec = _rec(tmp_path)
    for kind in ("log", "info", "debug"):
        rec.on_console(SimpleNamespace(type=kind, text="m"))
    assert not rec.path.exists() or _text(rec) == ""
    assert rec.failures == []


def test_on_pageerror(tmp_path):
    rec = _rec(tmp_path)
    rec.on_pageerror(SimpleNamespace(message="boom"))
    assert _text(rec) == "pageerror boom\n"
    assert rec.failures == ["pageerror boom"]


def test_on_requestfailed(tmp_path):
    rec = _rec(tmp_path)
    rec.on_requestfailed(SimpleNamespace(url="http://127.0.0.1:1/m.png", failure="net::ERR_UNSAFE_PORT"))
    assert _text(rec) == "requestfailed http://127.0.0.1:1/m.png net::ERR_UNSAFE_PORT\n"
    assert rec.failures == []


def test_on_requestfailed_none_failure(tmp_path):
    rec = _rec(tmp_path)
    rec.on_requestfailed(SimpleNamespace(url="http://h/x", failure=None))
    assert _text(rec) == "requestfailed http://h/x None\n"


def _item(rec=None):
    item = SimpleNamespace(stash=pytest.Stash())
    if rec is not None:
        item.stash[RECORDER_KEY] = rec
    return item


def test_hook_fails_on_recorded_failures(tmp_path):
    rec = _rec(tmp_path)
    rec.add("error", "x")
    g = uat_plugin.pytest_runtest_call(_item(rec))
    next(g)
    with pytest.raises(pytest.fail.Exception) as e:
        g.send(None)
    assert "error x" in str(e.value)


def test_hook_passes_without_failures(tmp_path):
    rec = _rec(tmp_path)
    rec.add("warning", "w1")
    g = uat_plugin.pytest_runtest_call(_item(rec))
    next(g)
    with pytest.raises(StopIteration):
        g.send(None)


def test_hook_passes_without_recorder():
    g = uat_plugin.pytest_runtest_call(_item())
    next(g)
    with pytest.raises(StopIteration):
        g.send(None)


def test_hook_propagates_test_exception(tmp_path):
    rec = _rec(tmp_path)
    rec.add("error", "x")
    g = uat_plugin.pytest_runtest_call(_item(rec))
    next(g)
    with pytest.raises(AssertionError, match="^t$"):
        g.throw(AssertionError("t"))
