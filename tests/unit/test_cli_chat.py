import pytest

from code_runner import chat
from code_runner.cli import main, parse_args
from code_runner.halt import PreconditionError


def test_parse_no_args_is_chat():
    a = parse_args([])
    assert a.command == "chat"
    assert a.max_cost == 5.0 and a.max_tokens == 2000000
    assert a.continue_ is False and a.resume is False and a.model is None


def test_parse_flags_without_subcommand():
    a = parse_args(["--continue", "--model", "m"])
    assert a.command == "chat" and a.continue_ is True and a.model == "m"


def test_parse_chat_explicit():
    a = parse_args(["chat", "--max-cost", "1.5", "--max-tokens", "10"])
    assert a.max_cost == 1.5 and a.max_tokens == 10


@pytest.mark.parametrize("argv", [["--max-cost", "0"], ["--max-cost", "nan"], ["--max-cost", "abc"],
                                  ["--max-tokens", "-5"]])
def test_parse_chat_bad_limits(argv):
    with pytest.raises(PreconditionError):
        parse_args(["chat", *argv])


def test_parse_run_defaults_unchanged():
    a = parse_args(["run", "--prompt", "x"])
    assert a.max_cost == 0.50 and a.max_tokens == 300000


def test_main_help_not_chat(monkeypatch):
    monkeypatch.setattr(chat, "main", lambda a: pytest.fail("chat.main called"))
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


@pytest.mark.parametrize("argv", [["--max-cost", "0"], ["chat", "--nope"], ["rnu"]], ids=" ".join)
def test_main_usage_error_next_step(argv, capsys):
    assert main(argv) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ")
    assert lines[0].endswith('; run "code-runner chat --help" to see the options')


@pytest.mark.parametrize("argv", [["run"], ["abort", "--nope"]], ids=" ".join)
def test_main_usage_error_batch_unchanged(argv, capsys):
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "chat --help" not in err


@pytest.mark.parametrize("argv,hint", [(["--nope"], True), (["run"], False)], ids=["chat", "run"])
def test_main_usage_error_reads_sys_argv(argv, hint, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["code-runner", *argv])
    assert main() == 2
    assert ("chat --help" in capsys.readouterr().err) is hint


def test_run_prints_no_start_line(tmp_path, monkeypatch, capsys):
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--prompt", "x", "--skip-uat"]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("error: not a git repository")


def test_main_dispatches_chat(monkeypatch):
    seen = []
    monkeypatch.setattr(chat, "main", lambda a: seen.append(a) or 0)
    assert main([]) == 0
    assert seen[0].command == "chat"
