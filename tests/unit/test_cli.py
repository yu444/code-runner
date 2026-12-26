import re
import tomllib
from pathlib import Path

import pytest

from code_runner import __version__
from code_runner.cli import main, parse_args
from code_runner.halt import PreconditionError


def test_tc14a_run_defaults():
    """TC-14a run defaults."""
    a = parse_args(["run", "--prompt", "fix add"])
    assert a.command == "run"
    assert a.max_cost == 0.50
    assert a.max_tokens == 300000
    assert a.prompt == "fix add"
    assert a.spec is None
    assert a.scope is None
    assert a.no_baseline is False
    assert a.skip_uat is False


def test_run_all_options():
    a = parse_args(["run", "--spec", "s.md", "--scope", "src/m", "--no-baseline", "--skip-uat",
                    "--max-cost", "1.25", "--max-tokens", "500"])
    assert a.spec == "s.md"
    assert a.prompt is None
    assert a.scope == "src/m"
    assert a.no_baseline is True
    assert a.skip_uat is True
    assert a.max_cost == 1.25 and isinstance(a.max_cost, float)
    assert a.max_tokens == 500 and isinstance(a.max_tokens, int)


def test_abort():
    assert parse_args(["abort"]).command == "abort"


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf", "-inf", ""])
def test_max_cost_invalid(value):
    with pytest.raises(PreconditionError, match="--max-cost"):
        parse_args(["run", "--prompt", "x", f"--max-cost={value}"])


def test_max_cost_smallest_positive():
    assert parse_args(["run", "--prompt", "x", "--max-cost", "1e-9"]).max_cost == 1e-9


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "abc"])
def test_max_tokens_invalid(value):
    with pytest.raises(PreconditionError, match="--max-tokens"):
        parse_args(["run", "--prompt", "x", f"--max-tokens={value}"])


def test_max_tokens_one_and_large():
    assert parse_args(["run", "--prompt", "x", "--max-tokens", "1"]).max_tokens == 1
    big = "99999999999999999999"
    assert parse_args(["run", "--prompt", "x", "--max-tokens", big]).max_tokens == int(big)


def test_spec_and_prompt_both():
    with pytest.raises(PreconditionError):
        parse_args(["run", "--spec", "s.md", "--prompt", "x"])


def test_spec_and_prompt_neither():
    with pytest.raises(PreconditionError):
        parse_args(["run"])


def test_no_command():
    for argv in (["bogus"],["run", "--prompt", "x", "--nope"]):
        with pytest.raises(PreconditionError):
            parse_args(argv)


def test_main_precondition_exit_2_one_line(capsys):
    assert main(["run"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: ")


def test_main_help_exits_0(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage" in out and "code-runner" in out


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out == f"code-runner {__version__}\n"


def test_version_matches_pyproject():
    text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text("utf-8")
    assert tomllib.loads(text)["project"]["version"] == __version__


@pytest.mark.parametrize("command", ["chat", "run"])
def test_version_only_on_program(capsys, command):
    assert main([command, "--version"]) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("error:")


def help_text(argv, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("argv,names", [
    (["--help"], {"--version", "run", "abort", "chat"}),
    (["chat", "--help"], {"--resume", "--continue", "--model", "--max-cost", "--max-tokens"}),
    (["run", "--help"], {"--spec", "--prompt", "--scope", "--no-baseline", "--skip-uat", "--max-cost",
                         "--max-tokens"}),
], ids=["program", "chat", "run"])
def test_help_describes_every_line(monkeypatch, capsys, argv, names):
    lines = help_text(argv, monkeypatch, capsys).splitlines()
    start = min(i for i, line in enumerate(lines) if line in ("positional arguments:", "options:"))
    items = [line for line in lines[start:] if line.startswith(" ")]
    assert len(items) >= 3
    assert [line for line in items if not re.match(r"^ +\S.*? {2,}\S", line)] == []
    assert names <= {line.split()[0] for line in items}


def test_help_description(monkeypatch, capsys):
    out = help_text(["--help"], monkeypatch, capsys)
    assert "Coding agent for your console" in out and "Stateless" not in out


def test_main_abort_calls_abort_run(tmp_path, monkeypatch):
    from code_runner import halt
    seen = []
    monkeypatch.setattr(halt, "abort_run", lambda r: seen.append(r) or 5)
    monkeypatch.chdir(tmp_path)
    assert main(["abort"]) == 5
    assert seen == [Path.cwd()]


def test_main_abort_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert main(["abort"]) == 0
    assert "nothing to abort" in capsys.readouterr().out


def test_main_run_precondition_exit_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    d = tmp_path / "plain"
    d.mkdir()
    monkeypatch.chdir(d)
    assert main(["run", "--prompt", "x", "--skip-uat"]) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert err.startswith("error: not a git repository")


def test_main_run_calls_pipeline(monkeypatch):
    from code_runner import pipeline, preflight
    monkeypatch.setattr(preflight, "check", lambda a, r: None)
    monkeypatch.setattr(pipeline, "run", lambda a, r: 7)
    assert main(["run", "--prompt", "x"]) == 7

