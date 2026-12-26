"""Plan parsing and validation (UC-02 A1)."""

import fnmatch
import json
import posixpath
import re
from pathlib import Path
from typing import TypedDict

from code_runner import repomap, runners
from code_runner.config import IgnoreRules
from code_runner.halt import Halt


class TargetFile(TypedDict):
    path: str
    new: bool


class Plan(TypedDict):
    TARGET_FILES: list[TargetFile]
    CONTEXT_FILES: list[str]
    TEST_FILES: list[str]
    TEST_CLASSES: list[str]
    STEP_PLAN: list[str]


MAX_CHARS = 60_000
KEYS = ("TARGET_FILES", "CONTEXT_FILES", "TEST_FILES", "TEST_CLASSES", "STEP_PLAN")

_PATH_REASONS = ("outside repository", "ignored", "protected", "outside scope", "unresolved")
_LIMITS = {"TARGET_FILES": (1, 5), "CONTEXT_FILES": (0, 5), "TEST_FILES": (1, 3)}
_PROTECTED_NAMES = (
    "requirements*.txt", "pyproject.toml", "package.json", "*.csproj", "package-lock.json",
    "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "pipfile.lock", "uv.lock",
    "packages.lock.json",
)


def _fail(detail: str) -> Halt:
    return Halt("FAILED_PLAN", detail)


def pitfall_detail(detail: str) -> str:
    for reason in _PATH_REASONS:
        suffix = f" ({reason})"
        if detail.endswith(suffix):
            return detail[: -len(suffix)]
    return "invalid plan"


def parse(text: str) -> dict:
    s = text.strip()
    if s.startswith("```") and s.endswith("```") and len(s) >= 6:
        lines = s.splitlines()
        s = "\n".join(lines[1:-1]) if len(lines) >= 2 else ""
    try:
        data = json.loads(s)
    except ValueError:
        raise _fail("plan is not valid JSON") from None
    if not isinstance(data, dict):
        raise _fail("plan is not a JSON object")
    return data


def _is_str_list(v: object) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _check_types(plan: dict) -> None:
    targets = plan["TARGET_FILES"]
    ok = isinstance(targets, list) and all(
        isinstance(t, dict) and isinstance(t.get("path"), str) and isinstance(t.get("new"), bool)
        for t in targets
    )
    if not ok:
        raise _fail("TARGET_FILES has the wrong type")
    if any(not t["path"].strip() for t in targets):
        raise _fail("TARGET_FILES has an empty path")
    for key in KEYS[1:]:
        if not _is_str_list(plan[key]):
            raise _fail(f"{key} has the wrong type")
        if key in ("CONTEXT_FILES", "TEST_FILES") and any(not p.strip() for p in plan[key]):
            raise _fail(f"{key} has an empty path")


def _is_absolute(norm: str) -> bool:
    return norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) is not None


def _protected(norm: str) -> bool:
    low = norm.lower()
    if low.startswith("tests/uat/") or low.split("/")[0] in (".git", ".agent"):
        return True
    base = posixpath.basename(low)
    return any(fnmatch.fnmatchcase(base, pat) for pat in _PROTECTED_NAMES)


def _check_path(p: str, norm: str, kind: str, new: bool, repo: Path, scope: str | None,
                ignore: IgnoreRules) -> None:
    root = repo.resolve()
    outside = _is_absolute(norm) or norm == ".." or norm.startswith("../")
    if not outside:
        try:
            (repo / norm).resolve().relative_to(root)
        except (ValueError, OSError):
            outside = True
    if outside:
        raise _fail(f"{p} (outside repository)")
    if ignore.match(norm):
        raise _fail(f"{p} (ignored)")
    if kind in ("TARGET_FILES", "TEST_FILES") and _protected(norm):
        raise _fail(f"{p} (protected)")
    if kind == "TARGET_FILES" and not repomap.in_scope(norm, scope):
        raise _fail(f"{p} (outside scope)")
    if not (repo / norm).is_file() and (kind == "CONTEXT_FILES" or (kind == "TARGET_FILES" and not new)):
        raise _fail(f"{p} (unresolved)")


def validate(plan: dict, repo: Path, scope: str | None, ignore: IgnoreRules) -> Plan:
    repo = Path(repo)
    for key in KEYS:
        if key not in plan:
            raise _fail(f"missing key {key}")
    _check_types(plan)
    for key, (lo, hi) in _LIMITS.items():
        n = len(plan[key])
        if not lo <= n <= hi:
            raise _fail(f"{key} has {n} entries (allowed {lo} to {hi})")
    kind = runners.detect(repo).kind
    n = len(plan["TEST_CLASSES"])
    if kind == "dotnet":
        if not 1 <= n <= 3:
            raise _fail(f"TEST_CLASSES has {n} entries (allowed 1 to 3)")
    elif n:
        raise _fail(f"TEST_CLASSES must be empty for a {kind} project")

    def norm_of(p: str) -> str:
        return posixpath.normpath(p.replace("\\", "/"))

    targets: list[TargetFile] = []
    for t in plan["TARGET_FILES"]:
        norm = norm_of(t["path"])
        _check_path(t["path"], norm, "TARGET_FILES", t["new"], repo, scope, ignore)
        targets.append({"path": norm, "new": t["new"]})
    lists: dict[str, list[str]] = {}
    for key in ("CONTEXT_FILES", "TEST_FILES"):
        lists[key] = []
        for p in plan[key]:
            norm = norm_of(p)
            _check_path(p, norm, key, False, repo, scope, ignore)
            lists[key].append(norm)

    total = 0
    for norm in dict.fromkeys([t["path"] for t in targets] + lists["CONTEXT_FILES"] + lists["TEST_FILES"]):
        f = repo / norm
        if f.is_file():
            total += len(f.read_bytes().decode("utf-8", errors="replace"))
    if total > MAX_CHARS:
        raise _fail(f"listed files total {total} characters (limit {MAX_CHARS})")

    return Plan(
        TARGET_FILES=targets,
        CONTEXT_FILES=lists["CONTEXT_FILES"],
        TEST_FILES=lists["TEST_FILES"],
        TEST_CLASSES=list(plan["TEST_CLASSES"]),
        STEP_PLAN=list(plan["STEP_PLAN"]),
    )
