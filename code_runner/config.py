"""Configuration loading: .env and .agent/config.toml (standard library only)."""

import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from code_runner.halt import PreconditionError


def user_env_path() -> Path:
    """The user settings file; a session in a repository without .env reads it."""
    return Path(os.path.expanduser("~/.code-runner/.env"))


def settings_path(repo: Path) -> Path:
    """The settings file a session uses: repo/.env when it is a file, else the user settings file."""
    path = repo / ".env"
    return path if path.is_file() else user_env_path()


def load_env(repo: Path) -> dict[str, str]:
    """Read repo/.env; values already in os.environ win; put the rest into os.environ."""
    return _load_env_file(repo / ".env")


def load_user_env() -> dict[str, str]:
    """Read the user settings file by the same rules as load_env."""
    return _load_env_file(user_env_path())


def _load_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, value = s.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    result = {k: os.environ.get(k, v) for k, v in values.items()}
    for key, value in values.items():
        if key not in os.environ:
            os.environ[key] = value
    return result


@dataclass
class Config:
    unit_test_cmd: str | None = None
    full_suite_cmd: str | None = None
    server_start_cmd: str | None = None
    health_url: str | None = None
    port: int | None = None
    health_timeout_s: int = 60
    permission_mode: str = "ask"  # "ask" | "accept-edits" | "plan"
    allow_commands: list[str] = field(default_factory=list)
    deny_commands: list[str] = field(default_factory=list)
    command_timeout_s: int = 120

    def require_uat(self) -> None:
        missing = [n for n in ("server_start_cmd", "health_url", "port") if getattr(self, n) is None]
        if missing:
            raise PreconditionError(
                "missing in .agent/config.toml: " + ", ".join(missing) + " (or use --skip-uat)"
            )


_STR_KEYS = ("unit_test_cmd", "full_suite_cmd", "server_start_cmd", "health_url")


def _invalid(text: str) -> PreconditionError:
    return PreconditionError(f"invalid .agent/config.toml: {text}")


def load_config(repo: Path) -> Config:
    """Read repo/.agent/config.toml into a Config; missing file gives defaults."""
    path = repo / ".agent" / "config.toml"
    if not path.is_file():
        return Config()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise _invalid(str(err)) from err
    known = {f.name for f in fields(Config)}
    for key, value in data.items():
        if key not in known:
            raise _invalid(f"unknown key {key}")
        if key in _STR_KEYS:
            if not isinstance(value, str):
                raise _invalid(f"{key} must be a string")
        elif key == "port":
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 65535:
                raise _invalid("port must be an integer from 1 to 65535")
        elif key == "health_timeout_s" and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise _invalid("health_timeout_s must be an integer greater than 0")
        elif key == "command_timeout_s" and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise _invalid("command_timeout_s must be an integer greater than 0")
        elif key == "permission_mode" and value not in ("ask", "accept-edits", "plan"):
            raise _invalid("permission_mode must be ask, accept-edits or plan")
        elif key in ("allow_commands", "deny_commands") and (
                not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value)):
            raise _invalid(f"{key} must be a list of non-empty strings")
    return Config(**data)


DEFAULT_IGNORE: tuple[str, ...] = (
    ".env*", "*.pem", "*.key", "secrets.*", "node_modules/", ".venv/", "bin/", "obj/",
)


def _glob_to_regex(pat: str) -> str:
    out: list[str] = []
    i, n = 0, len(pat)
    while i < n:
        if pat.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pat.startswith("/**", i) and i + 3 == n:
            out.append("/.*")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        elif pat[i] == "[" and "]" in pat[i + 1:]:
            j = pat.index("]", i + 1)
            out.append(pat[i:j + 1])
            i = j + 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    return "".join(out)


class IgnoreRules:
    """Gitignore-style rules (subset); the last matching rule decides."""

    def __init__(self, patterns: list[str]) -> None:
        self._rules: list[tuple[re.Pattern[str], bool, bool, bool]] = []
        for raw in patterns:
            line = raw.rstrip("\r\n").rstrip(" ")
            if not line or line.startswith("#"):
                continue
            negate = line.startswith("!")
            if negate:
                line = line[1:]
            line = line.removeprefix("\\")
            dir_only = line.endswith("/")
            if dir_only:
                line = line.rstrip("/")
            anchored = "/" in line
            line = line.removeprefix("/")
            if not line:
                continue
            self._rules.append((re.compile(_glob_to_regex(line)), negate, dir_only, anchored))

    def match(self, path: str) -> bool:
        p = path.replace("\\", "/")
        while p.startswith("./"):
            p = p[2:]
        segs = [s for s in p.split("/") if s]
        result = False
        for rx, negate, dir_only, anchored in self._rules:
            if anchored:
                cands = ["/".join(segs[: k + 1]) for k in range(len(segs))]
            else:
                cands = list(segs)
            if dir_only:
                cands = cands[:-1]
            if any(rx.fullmatch(c) for c in cands):
                result = not negate
        return result


def load_ignore(repo: Path) -> IgnoreRules:
    """DEFAULT_IGNORE followed by the lines of repo/.agentignore (if the file exists)."""
    path = Path(repo) / ".agentignore"
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    return IgnoreRules(list(DEFAULT_IGNORE) + lines)

