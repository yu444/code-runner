"""Temporary Git repository fixture helper: builds the Common-setup sample repo."""

import os
import subprocess
from pathlib import Path

_FILES = {
    "src/calc.py": "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n",
    "tests/unit/test_calc.py": (
        "import sys\n"
        "from pathlib import Path\n\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
        "from calc import sub  # noqa: E402\n\n\n"
        "def test_sub():\n"
        "    assert sub(5, 3) == 2\n"
    ),
    "requirements.txt": "pytest\n",
    ".gitignore": ".env\n",
}


def make_repo(root: Path, *, llm_base_url: str = "http://127.0.0.1:9/v1", chat: bool = False) -> Path:
    """Create the sample repo in root, commit it on branch main, return root.
    chat=True: the .env has no PLANNER_MODEL (the crepo of the interactive-mode common setup)."""
    root = Path(root)
    files = dict(_FILES)
    files[".env"] = (
        "OPENAI_API_KEY=sk-fake\n"
        f"OPENAI_API_BASE={llm_base_url}\n"
        + ("" if chat else "PLANNER_MODEL=openai/fake-planner\n")
        + "CODER_MODEL=openai/fake-coder\n"
    )
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    env = {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.name", "Test User"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "add", "-A"],
        ["git", "commit", "-m", "init"],
    ):
        subprocess.run(cmd, cwd=root, env=env, check=True, capture_output=True)
    return root
