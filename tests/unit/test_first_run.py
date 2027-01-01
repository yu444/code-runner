"""The first-run setup function (UC-08)."""

import io
import os

import pytest

from code_runner import config, preflight
from code_runner.halt import PreconditionError

KEY = "sk-secret-123"
INTRO = ("no settings yet; set up now (saved in {})\n1) GLM (z.ai)\n2) DeepSeek\n3) OpenAI\n"
         "4) other OpenAI-compatible service\n")
MINTTY = ("no settings yet; this window would show the key as you type it, "
          "so start the setup with: winpty code-runner\n")


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def asked(monkeypatch, tmp_path):
    """feed(*answers) queues the answers and returns the list of (function, prompt) calls."""
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    prompts = []

    def feed(*answers, tty=False):
        queue = list(answers)

        def reader(kind):
            def read(prompt=""):
                prompts.append((kind, prompt))
                answer = queue.pop(0) if queue else EOFError()
                if isinstance(answer, BaseException):
                    raise answer
                return answer
            return read

        monkeypatch.setattr("builtins.input", reader("input"))
        monkeypatch.setattr("getpass.getpass", reader("getpass"))
        monkeypatch.setattr("sys.stdin", Tty() if tty else io.StringIO())
        return prompts

    return feed


@pytest.mark.parametrize("answers,lines,model_prompt", [
    (["1", "", KEY], ["CODER_MODEL=openai/glm-4.6", "OPENAI_API_BASE=https://api.z.ai/api/paas/v4"],
     "model [glm-4.6]: "),
    (["2", "", KEY], ["CODER_MODEL=openai/deepseek-flash", "OPENAI_API_BASE=https://api.deepseek.com"],
     "model [deepseek-flash]: "),
    (["3", "", KEY], ["CODER_MODEL=openai/gpt-4o-mini"], "model [gpt-4o-mini]: "),
    (["3", "openai/x", KEY], ["CODER_MODEL=openai/x"], "model [gpt-4o-mini]: "),
    ([" 4 ", "http://h/v1", "m", KEY], ["CODER_MODEL=openai/m", "OPENAI_API_BASE=http://h/v1"], "model: "),
], ids=["glm", "deepseek", "openai", "one-prefix", "other"])
@pytest.mark.parametrize("tty", [False, True])
def test_tc178_written(asked, capsys, answers, lines, model_prompt, tty):
    """TC-178 the settings file holds exactly the answers, and the key is not printed."""
    prompts = asked(*answers, tty=tty)
    path = config.user_env_path()
    assert preflight.first_run(path) is True
    assert path.read_bytes() == "".join(f"{line}\n" for line in [*lines, f"OPENAI_API_KEY={KEY}"]).encode()
    assert ("input", model_prompt) in prompts
    assert prompts[-1] == ("getpass" if tty else "input", "API key: ")
    assert all(kind == "input" for kind, _ in prompts[:-1])
    assert capsys.readouterr() == (INTRO.format(path) + f"saved {path}\n", "")
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("answers", [
    [], [""], ["9"], ["12"],
    ["4"], ["4", ""], ["4", "ftp://x"], ["4", "http://h"], ["4", "http://h", ""],
    ["1"], ["1", ""],
    ["2", "", ""], ["2", "", "  "], ["2", "", "\x16"], ["2", "a\0b", KEY],
])
def test_stopped(asked, answers):
    asked(*answers)
    assert preflight.first_run(config.user_env_path()) is False
    assert not config.user_env_path().parent.exists()


def test_end_of_input_at_model(asked):
    prompts = asked("1")
    assert preflight.first_run(config.user_env_path()) is False
    assert prompts[-1] == ("input", "model [glm-4.6]: ")


@pytest.mark.parametrize("before", [[], ["4"], ["4", "http://h"], ["4", "http://h", "m"]],
                         ids=["choice", "address", "model", "key"])
@pytest.mark.parametrize("tty", [False, True])
def test_tc178_ctrl_c(asked, capsys, before, tty):
    """TC-178 Ctrl-C at any question saves nothing and ends with exit code 1."""
    asked(*before, KeyboardInterrupt(), tty=tty)
    with pytest.raises(SystemExit) as e:
        preflight.first_run(config.user_env_path())
    assert e.value.code == 1
    assert capsys.readouterr().out.endswith("\ninterrupted: nothing was saved\n")
    assert not config.user_env_path().parent.exists()


def test_path_is_a_folder(asked):
    asked("3", "", KEY)
    path = config.user_env_path()
    path.mkdir(parents=True)
    with pytest.raises(PreconditionError) as e:
        preflight.first_run(path)
    assert str(e.value).startswith(f"cannot write {path}: ")
    assert KEY not in str(e.value)


def test_existing_file_kept(asked):
    asked("3", "", KEY)
    path = config.user_env_path()
    path.parent.mkdir(parents=True)
    path.write_text("OLD=1\n", encoding="utf-8")
    with pytest.raises(PreconditionError, match="^cannot write "):
        preflight.first_run(path)
    assert path.read_text(encoding="utf-8") == "OLD=1\n"


def test_settings_folder_is_a_file(asked):
    asked("3", "", KEY)
    path = config.user_env_path()
    path.parent.parent.mkdir(parents=True)
    path.parent.write_text("mine\n", encoding="utf-8")
    with pytest.raises(PreconditionError) as e:
        preflight.first_run(path)
    assert str(e.value).startswith(f"cannot write {path}: ")
    assert KEY not in str(e.value)
    assert path.parent.read_text(encoding="utf-8") == "mine\n"


def test_answers_are_stripped(asked):
    asked("4", "  https://h/v1 ", " m ", f" {KEY}\t")
    assert preflight.first_run(config.user_env_path()) is True
    assert config.user_env_path().read_bytes() == (
        f"CODER_MODEL=openai/m\nOPENAI_API_BASE=https://h/v1\nOPENAI_API_KEY={KEY}\n".encode())


@pytest.mark.parametrize("answers,count", [
    (["9", "1", "", KEY], 1),
    (["4", "ftp://x", "http://h", "m", KEY], 2),
    (["4", "http://h", "", "m", KEY], 3),
    (["1", "", "", KEY], 3),
], ids=["choice", "address", "model", "key"])
def test_no_second_try(asked, answers, count):
    prompts = asked(*answers)
    assert preflight.first_run(config.user_env_path()) is False
    assert len(prompts) == count


@pytest.mark.parametrize("key", [f"{KEY}\x16", f"sk-\x1b[200~{KEY}", f"{KEY}\nX=1"])
@pytest.mark.parametrize("tty", [False, True])
def test_key_with_control_character_not_saved(asked, capsys, key, tty):
    asked("3", "", key, tty=tty)
    assert preflight.first_run(config.user_env_path()) is False
    assert not config.user_env_path().parent.exists()
    out, err = capsys.readouterr()
    assert KEY not in out + err


def test_end_of_input_ends_the_line(asked, capsys):
    asked("3", "")
    assert preflight.first_run(config.user_env_path()) is False
    assert capsys.readouterr().out == INTRO.format(config.user_env_path()) + "\n"


def test_ctrl_c_during_write_does_not_claim_nothing_saved(asked, capsys, monkeypatch):
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    asked("3", "", KEY)
    monkeypatch.setattr("os.open", interrupted)
    with pytest.raises(KeyboardInterrupt):
        preflight.first_run(config.user_env_path())
    assert "nothing was saved" not in capsys.readouterr().out


@pytest.mark.parametrize("program,tty", [("mintty", True), ("vscode", False), ("", False), (None, False)])
def test_tc191_questions_asked(asked, capsys, monkeypatch, program, tty):
    """TC-191 a terminal under mintty, or no terminal elsewhere, gets the questions."""
    prompts = asked("3", "", KEY, tty=tty)
    if program is not None:
        monkeypatch.setenv("TERM_PROGRAM", program)
    path = config.user_env_path()
    assert preflight.first_run(path) is True
    kind = "getpass" if tty else "input"
    assert prompts == [("input", "choose 1-4 (Enter to stop): "), ("input", "model [gpt-4o-mini]: "), (kind, "API key: ")]
    assert path.read_bytes() == f"CODER_MODEL=openai/gpt-4o-mini\nOPENAI_API_KEY={KEY}\n".encode()
    assert capsys.readouterr() == (INTRO.format(path) + f"saved {path}\n", "")


def test_mintty_without_terminal_asks_nothing(asked, capsys, monkeypatch):
    prompts = asked("3", "", KEY)
    monkeypatch.setenv("TERM_PROGRAM", "mintty")
    assert preflight.first_run(config.user_env_path()) is False
    assert prompts == []
    assert capsys.readouterr() == (MINTTY, "")
    assert not config.user_env_path().parent.exists()


@pytest.mark.parametrize("program", ["Mintty", "mintty-x", " mintty"])
def test_only_the_exact_name_is_refused(asked, capsys, monkeypatch, program):
    prompts = asked("3", "", KEY)
    monkeypatch.setenv("TERM_PROGRAM", program)
    assert preflight.first_run(config.user_env_path()) is True
    assert len(prompts) == 3
    assert "winpty" not in capsys.readouterr().out


def test_mintty_line_is_flushed(asked, monkeypatch):
    asked()
    monkeypatch.setenv("TERM_PROGRAM", "mintty")
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="utf-8", newline="\n")
    monkeypatch.setattr("sys.stdout", out)
    assert preflight.first_run(config.user_env_path()) is False
    assert raw.getvalue().decode() == MINTTY
