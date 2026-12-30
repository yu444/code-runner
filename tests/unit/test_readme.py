"""TC-85: README.md stays complete."""

import re
from pathlib import Path

import pytest

from code_runner import cli

README = Path(__file__).resolve().parents[2] / "README.md"
KNOWN_FLAGS = {
    "--spec", "--prompt", "--scope", "--no-baseline", "--skip-uat", "--max-cost", "--max-tokens",
}


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def missing_flags(readme_text: str, flags) -> list[str]:
    return sorted(flag for flag in flags if flag not in readme_text)


def _parser_flags(capsys) -> set[str]:
    with pytest.raises(SystemExit):
        cli.parse_args(["run", "--help"])
    out = capsys.readouterr().out
    return set(re.findall(r"--[a-z][a-z-]*", out)) - {"--help"}


def test_readme_not_a_sandbox():
    """TC-85 README says it is not a sandbox."""
    assert "not a sandbox" in _readme().lower()


def test_readme_names_env_and_config():
    """TC-85 README names .env and .agent/config.toml."""
    text = _readme()
    assert ".env" in text
    assert ".agent/config.toml" in text


def test_readme_names_every_run_flag(capsys):
    """TC-85 every flag the run parser accepts appears in README."""
    flags = _parser_flags(capsys)
    assert flags
    assert KNOWN_FLAGS <= flags
    assert missing_flags(_readme(), flags) == []


def test_readme_names_commands():
    """TC-85 README names both commands and --help."""
    text = _readme()
    for needle in ("code-runner run", "code-runner abort", "--help"):
        assert needle in text


def test_readme_check_detects_missing_flag(capsys):
    """TC-85 the flag check fails when a flag is missing from README."""
    flags = _parser_flags(capsys)
    text = _readme().replace("--max-tokens", "")
    assert missing_flags(text, flags) == ["--max-tokens"]


def test_readme_check_detects_every_missing_flag(capsys):
    """TC-85 the flag check reports each missing flag, sorted, not only the first."""
    flags = _parser_flags(capsys)
    text = _readme().replace("--skip-uat", "").replace("--max-cost", "")
    assert missing_flags(text, flags) == ["--max-cost", "--skip-uat"]


def test_parser_flags_exclude_help(capsys):
    """TC-85 the collected flags never include --help, so README is not asked to list it as a run flag."""
    flags = _parser_flags(capsys)
    assert "--help" not in flags
    assert all(flag.startswith("--") for flag in flags)


def _chat_section() -> str:
    text = _readme()
    start = text.index("## Interactive mode (code-runner chat)")
    end = text.find("\n## ", start + 3)
    return text[start:] if end == -1 else text[start:end]


def test_tc145_readme_chat_section():
    """TC-145 README describes chat mode."""
    text = _readme()
    for part in ("code-runner chat", "--continue", "--resume", "CHAT_MODEL", "AGENT.md", "/init"):
        assert part in text, part


def test_tc145_every_slash_command():
    """TC-145 every slash command from the code is in README."""
    from code_runner import chat_cmds

    text = _readme()
    assert [name for name in chat_cmds.HELP if f"`{name}`" not in text] == []


def test_tc145_modes_and_config_keys():
    """TC-145 permission modes, config keys and NO_COLOR are documented."""
    text = _readme()
    for part in ("ask", "accept-edits", "plan", "permission_mode", "allow_commands", "deny_commands",
                 "command_timeout_s", "NO_COLOR"):
        assert part in text, part


def test_readme_easy_start():
    text = _readme()
    for part in ("~/.code-runner/.env", "code-runner.cmd", "failed:"):
        assert part in text, part


def test_readme_bare_words():
    text = _readme()
    for part in ("`help`", "`?`", "`exit`", "`quit`"):
        assert part in text, part


def test_readme_test_commands():
    lines = _readme().splitlines()
    unit = next(ln for ln in lines if ln.startswith("| `unit_test_cmd`"))
    full = next(ln for ln in lines if ln.startswith("| `full_suite_cmd`"))
    assert "Replaces the targeted test command" in unit and "appended" in unit
    assert "baseline" in full and "regression" in full


def test_readme_version():
    text = _readme()
    assert "code-runner --version" in text and "`--version`" in text


def test_readme_has_no_open_defects():
    text = _readme()
    assert "Known open defects" not in text and "DEF-" not in text


def test_tc145_not_a_sandbox_in_chat_section():
    """TC-145 the chat section says it is not a sandbox."""
    assert "not a sandbox" in _chat_section().lower()