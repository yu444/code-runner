"""TC-161: docs/quickstart.md stays short and complete."""

from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "docs" / "quickstart.md"


def test_tc161_quickstart_page():
    """TC-161 the page names the start command, settings, git init and everyday commands in 60 lines."""
    text = PAGE.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 60
    for part in ("code-runner.cmd", r"\.code-runner\.env", "CODER_MODEL=openai/glm-4.6",
                 "OPENAI_API_BASE=https://api.z.ai/api/paas/v4", "OPENAI_API_KEY=<your key>", "git init",
                 "/diff", "/undo", "/test", "/commit", "/help", "/exit", "--continue"):
        assert part in text, part
