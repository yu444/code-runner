import csv
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from code_runner import state as state_mod
from code_runner.state import RUN_FILES, RunState


def _rows(st):
    with open(st.dir / "run_log.csv", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_save_then_load_roundtrip(tmp_path):
    st = RunState(tmp_path)
    st.meta = {
        "status": "RUN_IN_PROGRESS", "branch": "agent/x", "base_branch": "main", "base_sha": "a" * 40,
        "phase": "plan", "retries": [], "total_tokens": 0, "total_cost_usd": None,
    }
    st.save()
    assert RunState(tmp_path).load() == st.meta


def test_save_is_atomic_via_tmp_and_replace(tmp_path, monkeypatch):
    calls = []
    real = os.replace

    def rec(a, b):
        calls.append((Path(a).name, Path(b).name))
        real(a, b)

    monkeypatch.setattr(os, "replace", rec)
    st = RunState(tmp_path)
    st.meta = {"a": 1}
    st.save()
    assert calls == [("run_meta.json.tmp", "run_meta.json")]
    assert not list(st.dir.glob("*.tmp"))


def test_save_failure_leaves_old_file(tmp_path, monkeypatch):
    st = RunState(tmp_path)
    st.meta = {"a": 1}
    st.save()

    def boom(a, b):
        raise OSError("fail")

    monkeypatch.setattr(os, "replace", boom)
    st.meta = {"a": 2}
    with pytest.raises(OSError):
        st.save()
    assert json.loads((st.dir / "run_meta.json").read_text("utf-8")) == {"a": 1}


def test_write_json_plan(tmp_path):
    st = RunState(tmp_path)
    data = {"steps": [{"id": 1, "files": ["a.py"]}]}
    st.write_json("plan.json", data)
    assert json.loads((st.dir / "plan.json").read_text("utf-8")) == data


def test_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunState(tmp_path).load()


def test_log_call_header_once_and_rows(tmp_path):
    st = RunState(tmp_path)
    st.log_call("plan", "m1", 10, 5, 0.25, "ok")
    st.log_call("code", "m2", 7, 3, None, "error")
    text = (st.dir / "run_log.csv").read_text("utf-8")
    assert text.splitlines()[0] == "timestamp,phase,model,prompt_tokens,completion_tokens,cost_usd,status"
    rows = _rows(st)
    assert len(rows) == 3
    assert rows[1][1:] == ["plan", "m1", "10", "5", "0.25", "ok"]
    assert float(rows[1][5]) == 0.25
    assert rows[2][5] == ""


def test_log_call_timestamp_is_utc_iso(tmp_path):
    st = RunState(tmp_path)
    st.log_call("plan", "m", 1, 1, None, "ok")
    ts = _rows(st)[1][0]
    assert datetime.fromisoformat(ts).utcoffset() == timedelta(0)


def test_log_call_cut_status(tmp_path):
    st = RunState(tmp_path)
    st.log_call("plan", "m", 1, 1, None, "cut")
    assert _rows(st)[1][-1] == "cut"


def test_log_call_bad_status(tmp_path):
    st = RunState(tmp_path)
    with pytest.raises(ValueError):
        st.log_call("plan", "m", 1, 1, None, "done")
    assert not (st.dir / "run_log.csv").exists()


def test_add_retry_appends_in_order_and_saves(tmp_path):
    st = RunState(tmp_path)
    st.add_retry("code", "f1", "d1")
    st.add_retry("uat", "f2", "d2")
    assert RunState(tmp_path).load()["retries"] == [
        {"phase": "code", "failure": "f1", "diff": "d1"},
        {"phase": "uat", "failure": "f2", "diff": "d2"},
    ]


def _make_files(st, names):
    st.dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        (st.dir / n).write_text(f"content of {n}", encoding="utf-8")


def test_archive_moves_files_and_deletes_meta_last(tmp_path, monkeypatch):
    st = RunState(tmp_path)
    _make_files(st, RUN_FILES)
    order = []
    real = Path.unlink

    def rec(self, *a, **k):
        order.append(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", rec)
    out = st.archive()
    for n in RUN_FILES:
        assert (out / n).read_text("utf-8") == f"content of {n}"
        assert not (st.dir / n).exists()
    assert order[-1] == "run_meta.json"
    assert sorted(order) == sorted(RUN_FILES)
    assert not list((st.dir / "archive").glob("*.tmp"))


def test_archive_removes_leftover_tmp(tmp_path):
    st = RunState(tmp_path)
    _make_files(st, ["run_meta.json"])
    left = st.dir / "archive" / "20000101T000000Z.tmp"
    left.mkdir(parents=True)
    (left / "junk").write_text("x", encoding="utf-8")
    out = st.archive()
    assert not left.exists()
    assert (out / "run_meta.json").is_file()


def test_archive_same_second_no_collision(tmp_path, monkeypatch):
    class Frozen:
        @staticmethod
        def now(tz=None):
            return datetime(2030, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(state_mod, "datetime", Frozen)
    st = RunState(tmp_path)
    _make_files(st, ["run_meta.json"])
    a = st.archive()
    _make_files(st, ["run_meta.json"])
    b = st.archive()
    assert a != b
    assert a.name == "20300102T030405Z"
    assert b.name == "20300102T030405Z-1"


def test_archive_skips_missing_files(tmp_path):
    st = RunState(tmp_path)
    _make_files(st, ["run_meta.json", "run_log.csv"])
    out = st.archive()
    assert sorted(p.name for p in out.iterdir()) == ["run_log.csv", "run_meta.json"]
