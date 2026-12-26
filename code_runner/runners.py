"""Test runner detection, command building, running and output parsing."""

import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from code_runner.config import Config
from code_runner.halt import Halt, PreconditionError

PY = [sys.executable, "-m", "pytest"]
_MARKER = "\n...[truncated]...\n"


def split_cmd(cmd: str) -> list[str]:
    if not cmd or not cmd.strip():
        raise PreconditionError("empty command in .agent/config.toml")
    if os.name != "nt":
        return shlex.split(cmd)
    out = []
    for tok in shlex.split(cmd, posix=False):
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
            tok = tok[1:-1]
        out.append(tok)
    return out


@dataclass
class Runner:
    kind: str
    unit_test_cmd: str | None = None
    full_suite_cmd: str | None = None

    def targeted_cmds(self, plan: dict) -> list[list[str]]:
        files = list(plan.get("TEST_FILES", []))
        classes = list(plan.get("TEST_CLASSES", []))
        if self.unit_test_cmd:
            base = split_cmd(self.unit_test_cmd)
            if self.kind == "dotnet":
                return [base + [cls] for cls in classes]
            return [base + files]
        if self.kind == "python":
            return [PY + files + ["-q", "--tb=short"]]
        if self.kind == "dotnet":
            return [["dotnet", "test", "--filter", f"FullyQualifiedName~{cls}"] for cls in classes]
        return [["npm", "test", "--", *files]]

    def full_cmd(self) -> list[str]:
        if self.full_suite_cmd:
            return split_cmd(self.full_suite_cmd)
        if self.kind == "python":
            return PY + ["--ignore=tests/uat", "-q", "--tb=short"]
        if self.kind == "dotnet":
            return ["dotnet", "test"]
        return ["npm", "test"]

    def uat_cmd(self) -> list[str]:
        return PY + ["tests/uat", "-q", "--tb=short"]

    def classify(self, exit_code: int, *, uat: bool = False) -> str:
        if self.kind == "python" or uat:
            if exit_code == 0:
                return "pass"
            if exit_code == 1:
                return "fail"
            if exit_code == 5:
                raise Halt("FAILED_NO_TESTS", "exit 5")
            raise Halt("FAILED_TEST_RUNNER", f"exit {exit_code}")
        return "pass" if exit_code == 0 else "fail"


def detect(repo: Path, cfg: Config | None = None) -> Runner:
    repo = Path(repo)

    def has(*patterns: str) -> bool:
        return any(p.is_file() for pat in patterns for p in repo.glob(pat))

    if has("pyproject.toml", "setup.py", "requirements*.txt"):
        kind = "python"
    elif has("*.sln", "*.csproj"):
        kind = "dotnet"
    elif has("package.json"):
        kind = "node"
    else:
        raise PreconditionError(
            "no test runner detected (need pyproject.toml, setup.py, requirements*.txt, *.sln, *.csproj or package.json)"
        )
    if cfg is None:
        return Runner(kind)
    return Runner(kind, cfg.unit_test_cmd, cfg.full_suite_cmd)


def run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    exe = shutil.which(cmd[0]) or cmd[0]
    try:
        proc = subprocess.run(
            [exe, *cmd[1:]], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1", "PYTHONDONTWRITEBYTECODE": "1"},
            check=False,
        )
    except OSError:
        raise Halt("FAILED_TEST_RUNNER", f"cannot start {cmd[0]}") from None
    return proc.returncode, proc.stdout or ""


_FAIL_PATTERNS = (
    re.compile(r"^(?:FAILED|ERROR) (\S+)"),
    re.compile(r"^\s*Failed (\S+)"),
    re.compile(r"^\s*● (.+?)\s*$"),
)


def failing_tests(output: str) -> list[str]:
    names: list[str] = []
    for line in output.splitlines():
        for pat in _FAIL_PATTERNS:
            m = pat.match(line)
            if m:
                name = m.group(1)
                if name != "Test suite failed to run" and name not in names:
                    names.append(name)
                break
    return names


_DEP_RE = re.compile(
    r"ModuleNotFoundError: No module named '(?P<py>[^']+)'"
    r"|error CS0246: The type or namespace name '(?P<cs>[^']+)' could not be found"
    r"|Cannot find module '(?P<js>[^']+)'"
)


def missing_dependency(output: str, repo_map: str) -> str | None:
    for m in _DEP_RE.finditer(output):
        if m.group("py"):
            name = m.group("py").split(".")[0]
        elif m.group("cs"):
            name = m.group("cs")
        else:
            js = m.group("js")
            if js.startswith((".", "/")):
                continue
            parts = js.split("/")
            name = "/".join(parts[:2]) if js.startswith("@") else parts[0]
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        if not re.search(pattern, repo_map):
            return name
    return None


_PASSED = re.compile(r"(\d+) passed|Passed:\s*(\d+)|\bpass (\d+)")


def passed_count(output: str) -> int | None:
    matches = _PASSED.findall(output)
    if not matches:
        return None
    return int(next(g for g in matches[-1] if g))


def truncate(text: str, limit: int = 2000) -> str:
    if len(text) <= limit:
        return text
    if limit <= len(_MARKER):
        return text[:limit]
    room = limit - len(_MARKER)
    head = room // 2
    tail = room - head
    return text[:head] + _MARKER + text[-tail:]
