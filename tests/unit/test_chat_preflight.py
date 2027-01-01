import argparse
import io
import os
import subprocess

import litellm
import pytest

from code_runner import config, gitops, preflight
from code_runner.halt import PreconditionError
from code_runner.preflight import check_chat, unknown_model
from tests.support.repo_factory import make_repo

KEYS = ("OPENAI_API_KEY", "CHAT_MODEL", "CODER_MODEL", "PLANNER_MODEL", "OPENAI_API_BASE")


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


def clear(monkeypatch):
    for k in KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    clear(monkeypatch)
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # the first-run questions meet end of input


def missing_line():
    return (f".env file is missing; create {config.user_env_path()} with the lines CODER_MODEL=<model name> "
            "and OPENAI_API_KEY=<your key> (or the key your provider needs)")


NOT_IGNORED = ('.env is not git-ignored; add the line .env to .gitignore '
               '(if Git already tracks the file, also run "git rm --cached .env")')


def no_model_line(settings):
    return ("CODER_MODEL or CHAT_MODEL is missing in .env; "
            f"add the line CODER_MODEL=<model name> to {settings}")


def no_key_line(settings):
    return ("API key missing: OPENAI_API_KEY (needed by openai/fake-coder); "
            f"add OPENAI_API_KEY=<value> to {settings}")


def refusal(cwd):
    with pytest.raises(PreconditionError) as e:
        check_chat(args(), cwd)
    return str(e.value)


def write_user_file(**extra):
    path = config.user_env_path()
    path.parent.mkdir(parents=True)
    path.write_text(env_text(**extra), encoding="utf-8")
    return path


def args(model=None):
    return argparse.Namespace(model=model)


def env_text(**extra):
    base = {"OPENAI_API_KEY": "sk-fake", "OPENAI_API_BASE": "http://127.0.0.1:9/v1", "CODER_MODEL": "openai/fake-coder"}
    base.update(extra)
    return "".join(f"{k}={v}\n" for k, v in base.items() if v is not None)


def snapshot(root):
    files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if ".git" not in p.relative_to(root).parts)
    return git(root, "status", "--porcelain"), files


@pytest.fixture
def crepo(tmp_path):
    return make_repo(tmp_path / "r", chat=True)


def test_check_chat_ok_without_planner(crepo):
    root, model = check_chat(args(), crepo)
    assert root == crepo.resolve() and model == "openai/fake-coder"
    assert not (crepo / ".agent_run").exists()


def test_check_chat_chat_model_wins(crepo, monkeypatch):
    (crepo / ".env").write_text(env_text(CHAT_MODEL="openai/chat-x"), encoding="utf-8")
    assert check_chat(args(), crepo)[1] == "openai/chat-x"
    clear(monkeypatch)
    assert check_chat(args("openai/y"), crepo)[1] == "openai/y"


def test_check_chat_not_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    d = tmp_path / "plain"
    d.mkdir()
    with pytest.raises(PreconditionError, match="^not a git repository"):
        check_chat(args(), d)


def test_check_chat_env_missing(crepo):
    (crepo / ".env").unlink()
    assert refusal(crepo) == missing_line()


def test_check_chat_env_not_ignored(crepo):
    (crepo / ".gitignore").write_text("", encoding="utf-8")
    git(crepo, "commit", "-am", "x")
    assert refusal(crepo) == NOT_IGNORED


@pytest.mark.parametrize("coder", [None, ""])
def test_check_chat_no_model(crepo, coder):
    (crepo / ".env").write_text(env_text(CODER_MODEL=coder), encoding="utf-8")
    assert refusal(crepo) == no_model_line(crepo.resolve() / ".env")


def test_check_chat_key_missing(crepo):
    (crepo / ".env").write_text(env_text(OPENAI_API_KEY=None), encoding="utf-8")
    with pytest.raises(PreconditionError, match="^API key missing: OPENAI_API_KEY"):
        check_chat(args(), crepo)


def test_check_chat_from_subfolder(crepo):
    root, model = check_chat(args(), crepo / "src")
    assert root == crepo.resolve() and model == "openai/fake-coder"


def test_check_chat_dirty_tree_allowed(crepo):
    (crepo / "src" / "calc.py").write_text("x = 1\n", encoding="utf-8")
    (crepo / "notes.txt").write_text("n\n", encoding="utf-8")
    check_chat(args(), crepo)


def test_check_chat_invalid_config(crepo):
    (crepo / ".agent").mkdir()
    (crepo / ".agent" / "config.toml").write_text("x = [", encoding="utf-8")
    with pytest.raises(PreconditionError, match="^invalid .agent/config.toml"):
        check_chat(args(), crepo)


def test_check_chat_config_error_before_key_error(crepo):
    (crepo / ".env").write_text(env_text(OPENAI_API_KEY=None), encoding="utf-8")
    (crepo / ".agent").mkdir()
    (crepo / ".agent" / "config.toml").write_text("x = [", encoding="utf-8")
    with pytest.raises(PreconditionError, match=r"^invalid \.agent/config\.toml"):
        check_chat(args(), crepo)


def test_check_chat_no_provider_noise(crepo, monkeypatch, capsys):
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    with pytest.raises(PreconditionError, match="^unknown model: nosuchmodel "):
        check_chat(args("nosuchmodel"), crepo)
    assert capsys.readouterr().out == ""
    assert litellm.suppress_debug_info is True


def test_check_chat_no_runner_ok(crepo):
    (crepo / "requirements.txt").unlink()
    check_chat(args(), crepo)


@pytest.mark.parametrize("variant", ["env", "ignored", "model", "key", "config"])
def test_check_chat_writes_nothing(crepo, variant):
    if variant == "env":
        (crepo / ".env").unlink()
    elif variant == "ignored":
        (crepo / ".gitignore").write_text("", encoding="utf-8")
        git(crepo, "commit", "-am", "x")
    elif variant == "model":
        (crepo / ".env").write_text(env_text(CODER_MODEL=None), encoding="utf-8")
    elif variant == "key":
        (crepo / ".env").write_text(env_text(OPENAI_API_KEY=None), encoding="utf-8")
    else:
        (crepo / ".agent").mkdir()
        (crepo / ".agent" / "config.toml").write_text("x = [", encoding="utf-8")
    before = snapshot(crepo)
    with pytest.raises(PreconditionError):
        check_chat(args(), crepo)
    assert snapshot(crepo) == before


# ---- T29: user settings file and the next step in each error line ----

def test_user_file_used_without_repo_env(crepo):
    (crepo / ".env").unlink()
    write_user_file(CODER_MODEL="openai/user-model")
    before = snapshot(crepo)
    assert check_chat(args(), crepo) == (crepo.resolve(), "openai/user-model")
    assert snapshot(crepo) == before


def test_user_file_environment_wins(crepo, monkeypatch):
    (crepo / ".env").unlink()
    write_user_file(CODER_MODEL="openai/user-model")
    monkeypatch.setenv("CODER_MODEL", "openai/from-env")
    assert check_chat(args(), crepo)[1] == "openai/from-env"


def test_repo_env_used_alone(crepo):
    (crepo / ".env").write_text(env_text(OPENAI_API_KEY=None), encoding="utf-8")
    write_user_file(CHAT_MODEL="openai/user-chat")
    assert refusal(crepo) == no_key_line(crepo.resolve() / ".env")
    assert "CHAT_MODEL" not in os.environ


def test_user_file_not_ignored_check_skipped(crepo):
    (crepo / ".env").unlink()
    (crepo / ".gitignore").write_text("", encoding="utf-8")
    write_user_file()
    assert check_chat(args(), crepo)[1] == "openai/fake-coder"


def test_no_settings_file_refused_with_env(crepo, monkeypatch):
    (crepo / ".env").unlink()
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")
    assert refusal(crepo) == missing_line()


def test_repo_env_not_ignored_with_user_file(crepo):
    (crepo / ".gitignore").write_text("", encoding="utf-8")
    write_user_file()
    assert refusal(crepo) == NOT_IGNORED
    assert "CODER_MODEL" not in os.environ


@pytest.mark.parametrize("key,line", [("CODER_MODEL", no_model_line), ("OPENAI_API_KEY", no_key_line)],
                         ids=["no-model", "no-key"])
def test_user_file_incomplete(crepo, key, line):
    (crepo / ".env").unlink()
    settings = write_user_file(**{key: None})
    assert refusal(crepo) == line(settings)


@pytest.mark.parametrize("fault", ["utf-16", "null", "os-error"])
@pytest.mark.parametrize("where", ["repo", "user"])
def test_settings_unreadable(crepo, monkeypatch, where, fault):
    if where == "repo":
        settings, loader = crepo.resolve() / ".env", "load_env"
    else:
        (crepo / ".env").unlink()
        settings, loader = write_user_file(), "load_user_env"
    if fault == "utf-16":
        settings.write_text(env_text(), encoding="utf-16")
    elif fault == "null":
        settings.write_text(env_text(CODER_MODEL="a\0b"), encoding="utf-8")
    else:
        def denied(*_args):
            raise PermissionError("denied")

        monkeypatch.setattr(config, loader, denied)
    assert refusal(crepo) == f"cannot read {settings}; save it as plain text with UTF-8 encoding"


@pytest.mark.parametrize("variant", ["no-git", "config", "key"])
def test_error_lines_full(crepo, tmp_path, monkeypatch, variant):
    cwd = crepo
    if variant == "no-git":
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
        cwd = tmp_path / "plain"
        cwd.mkdir()
        expected = f'not a git repository: {cwd}; run "git init" in your project folder, then start again'
    elif variant == "config":
        (crepo / ".agent").mkdir()
        (crepo / ".agent" / "config.toml").write_text("x = [", encoding="utf-8")
        with pytest.raises(PreconditionError) as e:
            config.load_config(crepo)
        assert str(e.value).startswith("invalid .agent/config.toml: ")
        expected = f"{e.value}; correct that file, then start again"
    else:
        (crepo / ".env").write_text(env_text(OPENAI_API_KEY=None), encoding="utf-8")
        expected = no_key_line(crepo.resolve() / ".env")
    line = refusal(cwd)
    assert line == expected and "\n" not in line


def test_key_error_names_every_key(crepo, monkeypatch):
    monkeypatch.setattr(litellm, "validate_environment", lambda model: {"missing_keys": ["KEY_A", "KEY_B"]})
    assert refusal(crepo) == ("API key missing: KEY_A, KEY_B (needed by openai/fake-coder); "
                              f"add KEY_A=<value>, KEY_B=<value> to {crepo.resolve() / '.env'}")


def test_user_file_from_subfolder(crepo):
    (crepo / ".env").unlink()
    write_user_file(CODER_MODEL="openai/user-model")
    assert check_chat(args(), crepo / "src") == (crepo.resolve(), "openai/user-model")


def test_user_file_model_order(crepo, monkeypatch):
    (crepo / ".env").unlink()
    write_user_file(CHAT_MODEL="openai/user-chat")
    assert check_chat(args(), crepo)[1] == "openai/user-chat"
    clear(monkeypatch)
    assert check_chat(args("openai/flag"), crepo)[1] == "openai/flag"


def test_repo_env_wins_over_complete_user_file(crepo):
    write_user_file(CODER_MODEL="openai/user-model", OPENAI_API_KEY="sk-user")
    assert check_chat(args(), crepo)[1] == "openai/fake-coder"
    assert os.environ["OPENAI_API_KEY"] != "sk-user"


def test_user_file_config_error_before_key_error(crepo):
    (crepo / ".env").unlink()
    write_user_file(OPENAI_API_KEY=None)
    (crepo / ".agent").mkdir()
    (crepo / ".agent" / "config.toml").write_text("x = [", encoding="utf-8")
    line = refusal(crepo)
    assert line.startswith("invalid .agent/config.toml: ") and "API key missing" not in line


def test_user_settings_path_is_a_folder(crepo):
    (crepo / ".env").unlink()
    config.user_env_path().mkdir(parents=True)
    assert refusal(crepo) == missing_line()


def test_repo_root(crepo):
    assert gitops.repo_root(crepo / "src") == crepo.resolve()


# ---- T30: a model name whose provider is not known ----

def unknown_line(name):
    return (f"unknown model: {name} (provider not recognised); write the name as <provider>/<model>, "
            "for example openai/gpt-4o-mini")


@pytest.mark.parametrize("name", ["gpt-nope-unknown", "nope/foo", "openai"])
def test_unknown_model(name, capsys):
    assert unknown_model(name) == unknown_line(name)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("name", ["openai/any-name", "openai/fake-coder", "gpt-4o-mini"])
def test_known_model(name):
    assert unknown_model(name) == ""


@pytest.mark.parametrize("place", ["--model", "CHAT_MODEL", "CODER_MODEL", "user-file"])
def test_unknown_model_refused_at_start(crepo, place):
    name = "gpt-nope-unknown"
    settings = crepo.resolve() / ".env"
    if place == "user-file":
        (crepo / ".env").unlink()
        settings = write_user_file(CODER_MODEL=name)
    elif place != "--model":
        (crepo / ".env").write_text(env_text(**{place: name}), encoding="utf-8")
    before = snapshot(crepo)
    with pytest.raises(PreconditionError) as e:
        check_chat(args(name if place == "--model" else None), crepo)
    assert str(e.value) == f"{unknown_line(name)} (--model, or CHAT_MODEL or CODER_MODEL in {settings})"
    assert snapshot(crepo) == before


# ---- T37: first-run setup ----

SETUP_ANSWERS = "4\nhttp://127.0.0.1:9/v1\nfake-coder\nsk-new\n"


@pytest.fixture
def no_questions(monkeypatch):
    def asked(_settings):
        pytest.fail("first_run was called")

    monkeypatch.setattr(preflight, "first_run", asked)


def test_first_run_continues(crepo, monkeypatch):
    (crepo / ".env").unlink()
    monkeypatch.setattr("sys.stdin", io.StringIO(SETUP_ANSWERS))
    before = snapshot(crepo)
    assert check_chat(args(), crepo) == (crepo.resolve(), "openai/fake-coder")
    assert os.environ["OPENAI_API_KEY"] == "sk-new"
    assert snapshot(crepo) == before


def test_second_start_asks_nothing(crepo, monkeypatch, capsys):
    (crepo / ".env").unlink()
    monkeypatch.setattr("sys.stdin", io.StringIO(SETUP_ANSWERS))
    check_chat(args(), crepo)
    clear(monkeypatch)
    capsys.readouterr()
    assert check_chat(args(), crepo) == (crepo.resolve(), "openai/fake-coder")
    assert capsys.readouterr().out == ""
    assert os.environ["OPENAI_API_KEY"] == "sk-new"


def test_first_run_asks_even_with_a_model(crepo, monkeypatch, capsys):
    (crepo / ".env").unlink()
    monkeypatch.setenv("CODER_MODEL", "openai/from-env")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    with pytest.raises(PreconditionError) as e:
        check_chat(args("openai/flag"), crepo)
    assert str(e.value) == missing_line()
    assert "choose 1-4 (Enter to stop): " in capsys.readouterr().out
    assert not config.user_env_path().parent.exists()


def test_first_run_environment_wins(crepo, monkeypatch):
    (crepo / ".env").unlink()
    monkeypatch.setattr("sys.stdin", io.StringIO(SETUP_ANSWERS))
    monkeypatch.setenv("CODER_MODEL", "openai/from-env")
    assert check_chat(args(), crepo)[1] == "openai/from-env"
    assert "CODER_MODEL=openai/fake-coder\n" in config.user_env_path().read_text(encoding="utf-8")


@pytest.mark.parametrize("where", ["repo", "user"])
def test_settings_file_asks_nothing(crepo, no_questions, where):
    if where == "user":
        (crepo / ".env").unlink()
        write_user_file()
    assert check_chat(args(), crepo) == (crepo.resolve(), "openai/fake-coder")


def test_not_a_repository_asks_nothing(tmp_path, monkeypatch, no_questions):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert refusal(plain).startswith("not a git repository")


def test_run_asks_nothing(crepo, no_questions):
    (crepo / ".env").unlink()
    with pytest.raises(PreconditionError) as e:
        preflight.check(argparse.Namespace(spec=None, prompt="x", skip_uat=True), crepo)
    assert str(e.value) == ".env file is missing"


def test_mintty_refused_with_missing_line(crepo, monkeypatch, capsys):
    (crepo / ".env").unlink()
    monkeypatch.setenv("TERM_PROGRAM", "mintty")
    monkeypatch.setattr("sys.stdin", io.StringIO(SETUP_ANSWERS))
    before = snapshot(crepo)
    assert refusal(crepo) == missing_line()
    out = capsys.readouterr().out
    assert out.endswith("winpty code-runner\n") and "choose 1-4" not in out
    assert not config.user_env_path().parent.exists()
    assert snapshot(crepo) == before


def test_mintty_refused_with_a_model_and_reads_nothing(crepo, monkeypatch, capsys):
    (crepo / ".env").unlink()
    monkeypatch.setenv("TERM_PROGRAM", "mintty")
    monkeypatch.setenv("CODER_MODEL", "openai/from-env")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    stdin = io.StringIO(SETUP_ANSWERS)
    monkeypatch.setattr("sys.stdin", stdin)
    with pytest.raises(PreconditionError) as e:
        check_chat(args("openai/flag"), crepo)
    assert str(e.value) == missing_line()
    assert stdin.read() == SETUP_ANSWERS
    assert capsys.readouterr().out.count("winpty code-runner") == 1


@pytest.mark.parametrize("where", ["repo", "user"])
def test_mintty_with_settings_starts(crepo, monkeypatch, capsys, where):
    monkeypatch.setenv("TERM_PROGRAM", "mintty")
    if where == "user":
        (crepo / ".env").unlink()
        write_user_file()
    assert check_chat(args(), crepo) == (crepo.resolve(), "openai/fake-coder")
    assert "winpty" not in capsys.readouterr().out
