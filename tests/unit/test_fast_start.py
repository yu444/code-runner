"""Fast start: litellm is loaded only by the commands that use it (TC-152)."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from code_runner import chat_cmds, chat_store, gitops
from code_runner.budget import Budget
from code_runner.halt import Halt
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "agent/task-x"
CHILD = """\
import sys
from code_runner.cli import main
try:
    rc = main(sys.argv[1:])
except SystemExit as e:
    rc = e.code
loaded = any(m == "litellm" or m.startswith("litellm.") for m in sys.modules)
print("LITELLM", loaded)
sys.exit(rc)
"""
UNSET = ("OPENAI_API_KEY", "OPENAI_API_BASE", "CHAT_MODEL", "CODER_MODEL", "PLANNER_MODEL")
RUN = ["run", "--prompt", "x", "--skip-uat"]


def run_child(tmp_path, cwd, argv):
    env = {k: v for k, v in os.environ.items() if k not in UNSET}
    home = str(tmp_path / "home")
    env.update(FORCE_COLOR="0", NO_COLOR="1", GIT_CEILING_DIRECTORIES=str(tmp_path), PYTHONPATH=str(ROOT),
               PYTHONIOENCODING="utf-8", HOME=home, USERPROFILE=home)
    # The timeout is only a guard against a hang.
    return subprocess.run([sys.executable, "-c", CHILD, *argv], cwd=cwd, env=env, input="", capture_output=True,
                          encoding="utf-8", timeout=120, check=False)


def last_line(result):
    return (result.stdout.splitlines() or [""])[-1]


def assert_refused(result, message):
    assert result.returncode == 2, result.stderr
    assert result.stderr.startswith("error: ")
    assert message in result.stderr
    assert last_line(result) == "LITELLM False"


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _drop_env_key(repo, key):
    env = repo / ".env"
    lines = [ln for ln in env.read_text(encoding="utf-8").splitlines() if not ln.startswith(f"{key}=")]
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _nothing(repo):
    pass


def _env_missing(repo):
    (repo / ".env").unlink()


def _env_not_ignored(repo):
    (repo / ".gitignore").write_text("", encoding="utf-8")
    _git(repo, "commit", "-am", "empty ignore")


def _dirty(repo):
    (repo / "notes.txt").write_text("n\n", encoding="utf-8")


def _no_planner(repo):
    _drop_env_key(repo, "PLANNER_MODEL")


def _no_coder(repo):
    _drop_env_key(repo, "CODER_MODEL")


def _bad_config(repo):
    (repo / ".agent").mkdir()
    (repo / ".agent" / "config.toml").write_text("x = [", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "bad config")


def _no_runner(repo):
    _git(repo, "rm", "-q", "requirements.txt")
    _git(repo, "commit", "-m", "no runner")


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["run", "--help"], ["chat", "--help"], ["--version"]],
                         ids=" ".join)
def test_tc152_help(tmp_path, argv):
    """TC-152 help and the version do not load litellm."""
    r = run_child(tmp_path, tmp_path, argv)
    assert r.returncode == 0, r.stderr
    if argv != ["--version"]:
        assert "usage:" in r.stdout
    assert last_line(r) == "LITELLM False"


def test_tc152_abort_nothing(tmp_path):
    """TC-152 abort with nothing to abort does not load litellm."""
    r = run_child(tmp_path, make_repo(tmp_path / "repo"), ["abort"])
    assert r.returncode == 0, r.stderr
    assert "nothing to abort" in r.stdout
    assert last_line(r) == "LITELLM False"


def test_tc152_abort_real_run(tmp_path):
    """TC-152 abort of a halted run does not load litellm."""
    repo = make_repo(tmp_path / "repo")
    base = gitops.head_sha(repo)
    gitops.ensure_excluded(repo)
    gitops.create_branch(repo, BRANCH)
    state = RunState(repo)
    state.meta = {"base_commit_sha": base, "original_branch": "main", "branch_name": BRANCH, "server_pid": None}
    state.save()
    (repo / "src" / "calc.py").write_text("changed\n", encoding="utf-8")
    _git(repo, "commit", "-am", "agent change")
    r = run_child(tmp_path, repo, ["abort"])
    assert r.returncode == 0, r.stderr
    assert "abort: on main" in r.stdout
    assert "abort: deleted branch" in r.stdout
    assert last_line(r) == "LITELLM False"


@pytest.mark.parametrize("argv", [["chat"], []], ids=["chat", "default"])
def test_tc152_chat_without_env(tmp_path, argv):
    """TC-152 chat without .env is refused before litellm is loaded."""
    repo = make_repo(tmp_path / "repo", chat=True)
    _env_missing(repo)
    r = run_child(tmp_path, repo, argv)
    assert_refused(r, ".env file is missing")
    settings = tmp_path / "home" / ".code-runner" / ".env"
    assert r.stderr == (f"error: .env file is missing; create {settings} with the lines CODER_MODEL=<model name> "
                        "and OPENAI_API_KEY=<your key> (or the key your provider needs)\n")


def test_run_ignores_user_file(tmp_path):
    repo = make_repo(tmp_path / "repo")
    settings = tmp_path / "home" / ".code-runner" / ".env"
    settings.parent.mkdir(parents=True)
    (repo / ".env").replace(settings)
    r = run_child(tmp_path, repo, RUN)
    assert r.returncode == 2
    assert r.stderr == "error: .env file is missing\n"


@pytest.mark.parametrize(("setup", "message"), [
    (None, "not a git repository"),
    (_env_not_ignored, ".env is not git-ignored"),
    (_no_coder, "CODER_MODEL or CHAT_MODEL is missing in .env"),
    (_bad_config, "invalid .agent/config.toml"),
], ids=["no_git", "env_not_ignored", "no_model", "bad_config"])
def test_chat_errors_do_not_load(tmp_path, setup, message):
    repo = tmp_path / "repo"
    if setup is None:
        repo.mkdir()
    else:
        make_repo(repo, chat=True)
        setup(repo)
    assert_refused(run_child(tmp_path, repo, ["chat"]), message)


@pytest.mark.parametrize(("setup", "argv", "message"), [
    (_nothing, ["run", "--spec", "nope.md", "--skip-uat"], "spec file not found: nope.md"),
    (None, RUN, "not a git repository"),
    (_env_missing, RUN, ".env file is missing"),
    (_env_not_ignored, RUN, ".env is not git-ignored"),
    (_dirty, RUN, "working tree is dirty"),
    (_no_planner, RUN, "PLANNER_MODEL is missing in .env"),
    (_no_coder, RUN, "CODER_MODEL is missing in .env"),
    (_bad_config, RUN, "invalid .agent/config.toml"),
    (_nothing, ["run", "--prompt", "x"], "missing in .agent/config.toml: server_start_cmd, health_url, port"),
    (_no_runner, RUN, "no test runner detected"),
    (_nothing, ["run", "--prompt", "fix requirements.txt", "--skip-uat"],
     "the task names only requirements.txt, which code-runner never edits"),
], ids=["spec", "no_git", "env_missing", "env_not_ignored", "dirty", "no_planner", "no_coder", "bad_config",
        "uat_keys", "no_runner", "protected_only"])
def test_run_errors_do_not_load(tmp_path, setup, argv, message):
    repo = tmp_path / "repo"
    if setup is None:
        repo.mkdir()
    else:
        make_repo(repo)
        setup(repo)
    assert_refused(run_child(tmp_path, repo, argv), message)


def test_usage_error_does_not_load(tmp_path):
    r = run_child(tmp_path, tmp_path, ["run", "--prompt", "x", "--max-cost", "0"])
    assert_refused(r, "--max-cost must be a number greater than 0")


def test_control_valid_chat_loads_litellm(tmp_path):
    r = run_child(tmp_path, make_repo(tmp_path / "repo", chat=True), ["chat"])
    assert r.returncode == 0, r.stderr
    assert "no requests; session not saved" in r.stdout
    assert last_line(r) == "LITELLM True"


@pytest.mark.parametrize(("chat", "argv"), [(True, ["chat"]), (False, RUN)], ids=["chat", "run"])
def test_key_error_loads_litellm(tmp_path, chat, argv):
    """The API key check needs model information, so it is the first check that loads litellm."""
    repo = make_repo(tmp_path / "repo", chat=chat)
    _drop_env_key(repo, "OPENAI_API_KEY")
    r = run_child(tmp_path, repo, argv)
    assert r.returncode == 2, r.stderr
    assert "error: API key missing: OPENAI_API_KEY" in r.stderr
    assert last_line(r) == "LITELLM True"


@pytest.fixture
def broken_litellm(monkeypatch):
    """`import litellm` raises ImportError, as with a broken installation."""
    monkeypatch.setitem(sys.modules, "litellm", None)


def _budget(tmp_path, max_tokens):
    state = RunState(tmp_path)
    state.meta = {"total_tokens": 0, "total_cost_usd": 0.0}
    return Budget(max_tokens, 1.0, state)


def test_token_ceiling_does_not_need_litellm(tmp_path, broken_litellm):
    with pytest.raises(Halt) as e:
        _budget(tmp_path, 10).check("code", "m", 10, 1)
    assert (e.value.status, e.value.detail) == ("BUDGET_EXCEEDED", "code tokens")


def test_show_model_does_not_need_litellm(broken_litellm, capsys):
    chat_cmds._model(SimpleNamespace(model="openai/a"), " ")
    assert capsys.readouterr().out == "model: openai/a\n"


def test_broken_litellm_is_not_hidden(tmp_path, broken_litellm):
    """The imports are outside the `try` blocks: a broken install is an error, not "price unknown"."""
    budget = _budget(tmp_path, 1000)
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))
    session = SimpleNamespace(model="openai/a")
    with pytest.raises(ImportError):
        budget.check("code", "m", 1, 1)
    with pytest.raises(ImportError):
        budget.record("m", response, "code")
    with pytest.raises(ImportError):
        chat_store.context_window("m")
    with pytest.raises(ImportError):
        chat_cmds._model(session, "openai/b")
    assert session.model == "openai/a"
    assert budget.state.meta["total_tokens"] == 0


def _module_level_imports(node):
    """Names imported by code that runs at import time (not inside a function)."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(child, ast.Import):
            yield from (a.name for a in child.names)
        elif isinstance(child, ast.ImportFrom):
            yield child.module or ""
        yield from _module_level_imports(child)


def test_no_module_level_litellm_import():
    files = sorted((ROOT / "code_runner").glob("*.py"))
    assert len(files) >= 20
    bad = [f.name for f in files
           for name in _module_level_imports(ast.parse(f.read_text(encoding="utf-8")))
           if name.split(".")[0] == "litellm"]
    assert bad == []
