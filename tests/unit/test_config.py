import os
import subprocess
import sys

import pytest

from code_runner.config import (
    Config,
    load_config,
    load_env,
    load_user_env,
    settings_path,
    user_env_path,
)
from code_runner.halt import PreconditionError


def _env(tmp_path, monkeypatch, text, keys):
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_text(text, encoding="utf-8", newline="\n")
    result = load_env(tmp_path)
    # make sure keys written into os.environ are removed after the test
    for k in result:
        monkeypatch.setenv(k, os.environ[k])
    return result


def test_tc14_plain_key_value(tmp_path, monkeypatch):
    """TC-14 plain key=value."""
    r = _env(tmp_path, monkeypatch, "A=1\n", ["A"])
    assert r == {"A": "1"}
    assert os.environ["A"] == "1"


def test_tc14_double_and_single_quotes(tmp_path, monkeypatch):
    """TC-14 double and single quotes."""
    r = _env(tmp_path, monkeypatch, "B=\"hello world\"\nC='x=y # z'\n", ["B", "C"])
    assert r["B"] == "hello world"
    assert r["C"] == "x=y # z"


def test_tc14_unquoted_value_kept_as_written(tmp_path, monkeypatch):
    """TC-14 unquoted value kept as written."""
    r = _env(tmp_path, monkeypatch, "D=abc # not a comment\nE=a=b\n", ["D", "E"])
    assert r["D"] == "abc # not a comment"
    assert r["E"] == "a=b"


def test_tc14_mismatched_quote_kept(tmp_path, monkeypatch):
    """TC-14 mismatched quote kept."""
    r = _env(tmp_path, monkeypatch, "F=\"abc\nG=\"\n", ["F", "G"])
    assert r["F"] == '"abc'
    assert r["G"] == '"'


def test_tc14_comments_and_blank_lines_skipped(tmp_path, monkeypatch):
    """TC-14 comments and blank lines skipped."""
    text = "# X=1\n   # Y=2\n\n   \nNOEQUALS\nOK=yes\n=novalue\n"
    r = _env(tmp_path, monkeypatch, text, ["X", "Y", "NOEQUALS", "OK"])
    assert r == {"OK": "yes"}
    for k in ("X", "Y", "NOEQUALS", ""):
        assert k not in r


def test_tc14_whitespace_around_key_and_value(tmp_path, monkeypatch):
    """TC-14 whitespace around key and value."""
    assert _env(tmp_path, monkeypatch, "  H  =  v  \n", ["H"]) == {"H": "v"}


def test_tc14_environment_wins(tmp_path, monkeypatch):
    """TC-14 environment wins."""
    monkeypatch.setenv("I", "env")
    (tmp_path / ".env").write_text("I=file\n", encoding="utf-8")
    r = load_env(tmp_path)
    assert r["I"] == "env"
    assert os.environ["I"] == "env"


def test_tc14_crlf_and_bom(tmp_path, monkeypatch):
    """TC-14 CRLF and BOM."""
    for k in ("J", "K"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_bytes(b"\xef\xbb\xbfJ=1\r\nK=2\r\n")
    r = load_env(tmp_path)
    for k in r:
        monkeypatch.setenv(k, os.environ[k])
    assert r == {"J": "1", "K": "2"}


def test_tc14_duplicate_key_last_wins(tmp_path, monkeypatch):
    """TC-14 duplicate key last wins."""
    assert _env(tmp_path, monkeypatch, "L=1\nL=2\n", ["L"])["L"] == "2"


def test_tc14_missing_env_file_returns_empty(tmp_path):
    """TC-14 missing .env returns empty."""
    assert load_env(tmp_path) == {}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path


def test_user_env_path(home):
    assert user_env_path() == home / ".code-runner" / ".env"


def test_settings_path(home):
    repo = home / "repo"
    repo.mkdir()
    env = repo / ".env"
    assert settings_path(repo) == user_env_path()
    env.mkdir()
    assert settings_path(repo) == user_env_path()
    env.rmdir()
    env.write_text("A=1\n", encoding="utf-8")
    assert settings_path(repo) == env


def test_load_user_env(home, monkeypatch):
    data = b"\xef\xbb\xbfP=1\r\n# X=1\r\nQ=\"a b\"\r\nR=file\r\n"
    repo = home / "repo"
    results = []
    for path, load in ((repo / ".env", lambda: load_env(repo)), (user_env_path(), load_user_env)):
        path.parent.mkdir()
        path.write_bytes(data)
        for k in ("P", "Q"):
            monkeypatch.setenv(k, "x")  # so that the key is removed after the test
            monkeypatch.delenv(k)
        monkeypatch.setenv("R", "env")
        results.append(load())
        assert (os.environ["P"], os.environ["Q"], os.environ["R"]) == ("1", "a b", "env")
    assert results[0] == results[1] == {"P": "1", "Q": "a b", "R": "env"}


def test_load_user_env_missing(home):
    assert load_user_env() == {}


def test_user_env_path_without_home(monkeypatch):
    for k in ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.delenv(k, raising=False)
    assert user_env_path().parts[-2:] == (".code-runner", ".env")  # no exception, unlike Path.home()


def test_tc14_stdlib_only():
    """TC-14 config imports only the standard library."""
    script = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import code_runner.config\n"
        "names = sorted({m.split('.')[0] for m in set(sys.modules) - before}"
        " - set(sys.stdlib_module_names) - {'code_runner'})\n"
        "print(' '.join(names), end='')\n"
    )
    p = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True,
                       env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"})
    assert p.returncode == 0, p.stderr
    assert p.stdout == ""


def _toml(tmp_path, text):
    d = tmp_path / ".agent"
    d.mkdir(exist_ok=True)
    (d / "config.toml").write_text(text, encoding="utf-8")
    return load_config(tmp_path)


def test_tc14a_config_defaults_no_file(tmp_path):
    """TC-14a config defaults without a file."""
    c = load_config(tmp_path)
    assert c.health_timeout_s == 60
    assert c.unit_test_cmd is None and c.full_suite_cmd is None and c.server_start_cmd is None
    assert c.health_url is None and c.port is None


def test_tc14a_config_without_health_timeout(tmp_path):
    """TC-14a config without health_timeout_s."""
    c = _toml(tmp_path, 'port = 8000\nhealth_url = "http://127.0.0.1:8000/health"\n')
    assert c.health_timeout_s == 60
    assert c.port == 8000


def test_config_all_keys_read(tmp_path):
    c = _toml(tmp_path, (
        'unit_test_cmd = "u"\nfull_suite_cmd = "f"\nserver_start_cmd = "s"\n'
        'health_url = "h"\nport = 8080\nhealth_timeout_s = 5\n'
    ))
    assert c == Config("u", "f", "s", "h", 8080, 5)


def test_config_invalid_toml(tmp_path):
    with pytest.raises(PreconditionError) as e:
        _toml(tmp_path, "port = \n")
    assert str(e.value).startswith("invalid .agent/config.toml")


def test_config_unknown_key(tmp_path):
    with pytest.raises(PreconditionError, match="prot"):
        _toml(tmp_path, "prot = 1\n")


@pytest.mark.parametrize("line", [
    'port = "80"', "port = 0", "port = 65536", "port = true", "health_timeout_s = 0",
    "health_timeout_s = -1", "health_timeout_s = 1.5", "health_timeout_s = true",
    "unit_test_cmd = 1", "health_url = []",
])
def test_config_wrong_types(tmp_path, line):
    with pytest.raises(PreconditionError):
        _toml(tmp_path, line + "\n")


@pytest.mark.parametrize("line,key,value", [
    ("port = 1", "port", 1), ("port = 65535", "port", 65535), ("health_timeout_s = 1", "health_timeout_s", 1),
])
def test_config_boundaries_accepted(tmp_path, line, key, value):
    assert getattr(_toml(tmp_path, line + "\n"), key) == value


def test_require_uat_missing_keys():
    with pytest.raises(PreconditionError) as e:
        Config().require_uat()
    assert "server_start_cmd, health_url, port" in str(e.value)
    with pytest.raises(PreconditionError) as e:
        Config(server_start_cmd="x", health_url="u").require_uat()
    msg = str(e.value)
    assert "port" in msg and "server_start_cmd" not in msg and "health_url" not in msg


def test_require_uat_complete():
    assert Config(server_start_cmd="x", health_url="u", port=1).require_uat() is None


def test_env_empty_file_and_empty_quoted_value(tmp_path, monkeypatch):
    assert _env(tmp_path, monkeypatch, "", []) == {}
    r = _env(tmp_path, monkeypatch, "M=\"\"\nN=''\nO=\n", ["M", "N", "O"])
    assert r == {"M": "", "N": "", "O": ""}


def test_config_empty_file_gives_defaults(tmp_path):
    c = _toml(tmp_path, "")
    assert c.health_timeout_s == 60 and c.port is None


def test_config_session_keys_defaults(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.permission_mode == "ask" and cfg.allow_commands == [] and cfg.deny_commands == []
    assert cfg.command_timeout_s == 120


def test_config_session_keys_read(tmp_path):
    cfg = _toml(tmp_path, 'permission_mode = "plan"\nallow_commands = ["echo", "git status"]\n'
                          'deny_commands = ["npm"]\ncommand_timeout_s = 7\n')
    assert cfg.permission_mode == "plan" and cfg.allow_commands == ["echo", "git status"]
    assert cfg.deny_commands == ["npm"] and cfg.command_timeout_s == 7


@pytest.mark.parametrize("line,key", [
    ('permission_mode = "auto"', "permission_mode"), ('allow_commands = "echo"', "allow_commands"),
    ("deny_commands = [1]", "deny_commands"), ('deny_commands = [" "]', "deny_commands"),
    ("command_timeout_s = 0", "command_timeout_s"), ("command_timeout_s = -1", "command_timeout_s"),
    ("command_timeout_s = true", "command_timeout_s"), ("command_timeout_s = 1.5", "command_timeout_s"),
])
def test_config_session_keys_invalid(tmp_path, line, key):
    with pytest.raises(PreconditionError) as e:
        _toml(tmp_path, line + "\n")
    assert key in str(e.value)