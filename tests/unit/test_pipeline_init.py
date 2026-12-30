import builtins
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from code_runner import gitops, pipeline, preflight, runners
from code_runner.cli import parse_args
from code_runner.gitops import GitError
from code_runner.halt import Halt
from code_runner.state import LOG_HEADER, RunState
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)


@pytest.fixture(autouse=True)
def no_planning(monkeypatch):
    monkeypatch.setattr(pipeline, "plan_phase", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "code_phase", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "test_phase", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "squash_phase", lambda *a, **k: None)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "change")


def go(repo, *extra):
    args = parse_args(["run", "--skip-uat", *(extra or ("--prompt", "fix add"))])
    preflight.check(args, repo)
    return pipeline.run(args, repo)


def meta(repo):
    return json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))


def test_init_creates_branch_and_meta(repo, tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text("do it", encoding="utf-8")
    head = gitops.head_sha(repo)
    assert go(repo, "--spec", str(spec)) == 0
    branch = gitops.current_branch(repo)
    assert re.fullmatch(r"agent/task-\d{8}T\d{6}Z", branch)
    m = meta(repo)
    assert m["base_commit_sha"] == head
    assert m["original_branch"] == "main"
    assert m["branch_name"] == branch
    assert m["total_tokens"] == 0
    assert m["server_pid"] is None
    assert m["retries"] == []


def test_task_spec_copied_bytes(repo, tmp_path):
    spec = tmp_path / "spec.md"
    data = "café\r\nline two\r\n".encode()
    spec.write_bytes(data)
    go(repo, "--spec", str(spec))
    assert (repo / ".agent_run" / "task_spec.md").read_bytes() == data


def test_task_spec_prompt(repo):
    go(repo, "--prompt", "fix add")
    assert (repo / ".agent_run" / "task_spec.md").read_text("utf-8") == "fix add"


def test_run_log_header(repo):
    go(repo, "--no-baseline", "--prompt", "x")
    buf = io.StringIO(newline="")
    csv.writer(buf).writerow(LOG_HEADER)
    expected = buf.getvalue().encode("utf-8")
    assert expected == b"timestamp,phase,model,prompt_tokens,completion_tokens,cost_usd,status\r\n"
    path = repo / ".agent_run" / "run_log.csv"
    assert path.read_bytes() == expected
    RunState(repo).log_call("plan", "m", 1, 2, 0.1, "ok")
    lines = path.read_bytes().splitlines()
    assert len(lines) == 2
    assert lines[1].startswith(b"20")


def test_exclude_once(repo):
    gitignore = (repo / ".gitignore").read_bytes()
    go(repo, "--no-baseline", "--prompt", "x")
    branch = gitops.current_branch(repo)
    git(repo, "checkout", "main")
    git(repo, "branch", "-D", branch)
    shutil.rmtree(repo / ".agent_run")
    go(repo, "--no-baseline", "--prompt", "x")
    lines = (repo / ".git" / "info" / "exclude").read_text("utf-8").splitlines()
    assert lines.count(".agent_run/") == 1
    assert ".agent_run" not in git(repo, "status", "--porcelain")
    assert (repo / ".gitignore").read_bytes() == gitignore


def test_baseline_records_failures(repo):
    write(repo / "tests" / "unit" / "test_calc.py",
          (repo / "tests" / "unit" / "test_calc.py").read_text("utf-8") + "\n\ndef test_old_bug():\n    assert False\n")
    write(repo / "tests" / "uat" / "test_x.py", "def test_uat_fail():\n    assert False\n")
    commit(repo)
    go(repo)
    assert meta(repo)["baseline_failures"] == ["tests/unit/test_calc.py::test_old_bug"]


def test_baseline_all_pass(repo):
    go(repo)
    assert meta(repo)["baseline_failures"] == []


def test_baseline_runner_error_halts(repo, monkeypatch, capsys):
    monkeypatch.setattr(runners, "run", lambda cmd, cwd: (1, "No module named pytest"))
    assert go(repo) == 1
    out = capsys.readouterr().out
    assert "HALT FAILED_TEST_RUNNER" in out and "No module named pytest" in out


def test_no_baseline_skips_run(repo, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("runners.run called")
    monkeypatch.setattr(runners, "run", boom)
    assert go(repo, "--no-baseline", "--prompt", "x") == 0
    assert meta(repo)["baseline_failures"] == []
    assert "baseline: skipped" in capsys.readouterr().out


def test_baseline_uses_full_suite_cmd(repo):
    # TOML literal string and the shell-quoted -c argument allow no quote characters, so build the text with chr()
    script = "print(chr(70)+chr(65)+chr(73)+chr(76)+chr(69)+chr(68), chr(116)+chr(101)+chr(115)+chr(116)+chr(115)+chr(47)+chr(97)+chr(46)+chr(112)+chr(121)+chr(58)+chr(58)+chr(116)); raise SystemExit(1)"
    write(repo / ".agent" / "config.toml", f'full_suite_cmd = \'"{sys.executable}" -c "{script}"\'\n')
    commit(repo)
    go(repo)
    assert meta(repo)["baseline_failures"] == ["tests/a.py::t"]


BASELINE = "baseline: running the full suite: "


def record_run(monkeypatch):
    cmds = []

    def run(cmd, cwd):
        cmds.append(cmd)
        return 0, ""

    monkeypatch.setattr(runners, "run", run)
    return cmds


def set_config(repo, text):
    write(repo / ".agent" / "config.toml", text)
    commit(repo)


def test_tc182_baseline_line_names_built_in_command(repo, monkeypatch, capsys):
    """TC-182 the baseline line names the built-in command; unit_test_cmd does not change it."""
    set_config(repo, "unit_test_cmd = 'python -m pytest -x'\n")
    cmds = record_run(monkeypatch)
    assert go(repo) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith(BASELINE)]
    assert len(lines) == 1
    assert lines[0].endswith("-m pytest --ignore=tests/uat -q --tb=short")
    assert " -x" not in lines[0]
    assert cmds == [runners.Runner("python").full_cmd()]


def test_tc182_baseline_line_names_full_suite_cmd(repo, monkeypatch, capsys):
    """TC-182 the baseline line names full_suite_cmd when it is set."""
    set_config(repo, "unit_test_cmd = 'python -m pytest -x'\nfull_suite_cmd = 'python -m pytest -q tests/unit'\n")
    cmds = record_run(monkeypatch)
    assert go(repo) == 0
    assert BASELINE + "python -m pytest -q tests/unit" in capsys.readouterr().out.splitlines()
    assert cmds == [["python", "-m", "pytest", "-q", "tests/unit"]]


def test_baseline_line_flushed_before_the_run(repo, monkeypatch, capsys):
    seen, flushes = [], []
    real_print = builtins.print

    def spy(*args, **kwargs):
        if args and str(args[0]).startswith(BASELINE):
            flushes.append(kwargs.get("flush"))
        real_print(*args, **kwargs)

    def run(cmd, cwd):
        seen.append(capsys.readouterr().out)
        return 0, ""

    monkeypatch.setattr(builtins, "print", spy)
    monkeypatch.setattr(runners, "run", run)
    assert go(repo) == 0
    assert len(seen) == 1 and BASELINE in seen[0]
    assert flushes == [True]


def test_baseline_line_not_printed_when_skipped(repo, capsys):
    assert go(repo, "--no-baseline", "--prompt", "x") == 0
    out = capsys.readouterr().out
    assert "baseline: skipped" in out and "running the full suite" not in out


def test_baseline_line_unencodable_path(repo, monkeypatch):
    set_config(repo, "full_suite_cmd = 'python café/run.py'\n")
    cmds = record_run(monkeypatch)
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", out)
    assert go(repo) == 0
    out.flush()
    assert b"caf?/run.py" in raw.getvalue()
    assert cmds == [["python", "café/run.py"]]


def test_baseline_exit5_no_halt(repo, monkeypatch, capsys):
    monkeypatch.setattr(runners, "run", lambda cmd, cwd: (5, ""))
    assert go(repo) == 0
    assert meta(repo)["baseline_failures"] == []
    assert "HALT" not in capsys.readouterr().out


def test_run_in_progress(repo, capsys):
    git(repo, "checkout", "-b", "agent/task-old")
    branches = git(repo, "branch", "--list")
    log = git(repo, "log", "--all", "--oneline")
    exclude = (repo / ".git" / "info" / "exclude").read_bytes()
    assert go(repo) == 1
    out = capsys.readouterr().out
    assert "HALT RUN_IN_PROGRESS" in out
    assert "branch: agent/task-old" in out
    assert "code-runner abort" in out
    assert gitops.current_branch(repo) == "agent/task-old"
    assert git(repo, "branch", "--list") == branches
    assert git(repo, "log", "--all", "--oneline") == log
    assert (repo / ".git" / "info" / "exclude").read_bytes() == exclude
    assert not (repo / ".agent_run").exists()
    assert not (repo / ".agent" / "pitfalls.md").exists()


def test_meta_saved_before_branch(repo, monkeypatch, capsys):
    def boom(r, n):
        raise GitError("nope")
    monkeypatch.setattr(gitops, "create_branch", boom)
    assert go(repo) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err
    assert "GitError" in err
    assert "nope" in err
    assert meta(repo)["original_branch"] == "main"


def test_runner_cannot_start_halt(repo, monkeypatch, capsys):
    def boom(cmd, cwd):
        raise Halt("FAILED_TEST_RUNNER", "cannot start x")
    monkeypatch.setattr(runners, "run", boom)
    assert go(repo) == 1
    out = capsys.readouterr().out
    assert "HALT FAILED_TEST_RUNNER: cannot start x" in out
    assert "branch: agent/task-" in out
