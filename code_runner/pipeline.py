"""Task pipeline: UC-01 initialization and UC-02 planning (later phases come in T09+)."""

import argparse
import contextlib
import csv
import os
import subprocess
import sys
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path

from code_runner import config, gitops, halt, llm, patcher, plan, prompts, repomap, runners, uat
from code_runner.budget import Budget
from code_runner.halt import Halt
from code_runner.plan import Plan
from code_runner.state import LOG_HEADER, RunState

PLANNER_MAX_TOKENS = 2000
CODER_MAX_TOKENS = 4000
PITFALL_LINES = 30
PITFALL_MAX_TOKENS = 100
SUBJECT_MAX = 72
PROGRESS_INTERVAL_S = 60
BASELINE_HINT = ("baseline: for a smaller test command set full_suite_cmd in .agent/config.toml "
                 "(also used for the check after the change)")


def _branch_name() -> str:
    return "agent/task-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def run(args: argparse.Namespace, repo: Path) -> int:
    state = RunState(repo)
    old_branch = None
    try:
        if (state.dir / "run_meta.json").is_file():
            old_branch = state.load().get("branch_name")
            uat.recover_orphan(state, config.load_config(repo))
        init_run(args, repo, state)
        budget = Budget(args.max_tokens, args.max_cost, state)
        plan_obj = plan_phase(args, repo, state, budget)
        code_phase(args, repo, state, budget, plan_obj)
        test_phase(args, repo, state, budget, plan_obj)
        uat_phase(args, repo, state, budget, plan_obj)
        squash_phase(args, repo, state, budget)
        return 0
    except (Exception, KeyboardInterrupt) as err:  # noqa: BLE001 - HLD §5: any unexpected error ends the run with exit 1
        halt.ignore_interrupts()
        if halt.interrupted or isinstance(err, KeyboardInterrupt):
            branch = state.meta.get("branch_name")
            if branch in (None, old_branch) or gitops.current_branch(repo) != branch:
                raise KeyboardInterrupt from None  # this run has no agent branch yet: cli prints the line
            return halt.handle_halt(repo, state, Halt("INTERRUPTED", "stopped by Ctrl-C"))
        if isinstance(err, Halt):
            return halt.handle_halt(repo, state, err)
        traceback.print_exc()
        with contextlib.suppress(Exception):
            pid = state.meta.get("server_pid")
            if pid and not uat.end_server(state, pid):
                print(uat.STILL_RUNNING.format(pid=pid))
        if state.meta.get("branch_name"):
            with contextlib.suppress(Exception):
                gitops.checkpoint(repo, "wip: halted error")
        return 1


def commit_subject(spec: str) -> str:
    s = spec.lstrip("﻿")
    lines = s.splitlines()
    line = lines[0].strip() if lines else ""
    return ("feat: " + line)[:SUBJECT_MAX].rstrip()


def first_line(answer: str) -> str | None:
    for line in answer.splitlines():
        if line.strip():
            return line.strip()
    return None


def pitfall_message(retry: dict) -> str:
    return ("## Failure (truncated)\n" + runners.truncate(retry["failure"], 2000)
            + "\n\n## Diff applied by the retry\n" + (retry["diff"] or "(empty)"))


def summary_table(files_changed: int, tests_passed: int | None, total_tokens: int,
                  total_cost_usd: float | None) -> str:
    tests = "unknown" if tests_passed is None else str(tests_passed)
    cost = "unknown" if total_cost_usd is None else f"{total_cost_usd:.6f}"
    return "\n".join([
        "| item | value |",
        "|---|---|",
        f"| files changed | {files_changed} |",
        f"| tests passed | {tests} |",
        f"| total tokens | {int(total_tokens)} |",
        f"| total USD | {cost} |",
    ])


def squash_phase(args: argparse.Namespace, repo: Path, state: RunState, budget: Budget) -> None:
    base = state.meta["base_commit_sha"]
    spec = (state.dir / "task_spec.md").read_bytes().decode("utf-8", "replace")
    subject = commit_subject(spec)
    gitops.squash(repo, base, subject)
    if gitops.head_sha(repo) == base:
        print("squash: nothing to commit")
    else:
        print(f"squash: {subject}")
    retries = state.meta.get("retries") or []
    if not retries:
        print("pitfall: no retries")
    else:
        text = None
        try:
            text = llm.call(budget, "pitfall", os.environ["CODER_MODEL"].strip(), prompts.PITFALL_SYSTEM,
                            pitfall_message(retries[-1]), PITFALL_MAX_TOKENS)
        except Halt as h:
            if h.status != "BUDGET_EXCEEDED":
                raise
            print(f"pitfall: skipped, no budget left ({h.detail})")
        if text is not None:
            line = first_line(text)
            if line is None:
                print("pitfall: empty answer dropped")
            else:
                halt.append_pitfall(repo, line)
                print("pitfall: appended to .agent/pitfalls.md")
    files = len(gitops.changed_files(repo, base))
    tokens = state.meta.get("total_tokens") or 0
    cost = state.meta.get("total_cost_usd")
    final = state.archive()
    print(f"archive: {final.relative_to(repo).as_posix()}")
    print(summary_table(files, state.tests_passed, tokens, cost))


def _file_section(repo: Path, path: str) -> str:
    root = Path(repo).resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"path outside repository: {path}")
    if not target.exists():
        return f"### {path}\n(new file: does not exist yet; return its full content)"
    text = target.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    if not text.endswith("\n"):
        text += "\n"
    return f"### {path}\n```\n{text}```"


def _plan_section(plan_obj: Plan) -> str:
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(plan_obj["STEP_PLAN"], 1))
    return f"## Plan\n{steps}"


def _sections(repo: Path, paths: list[str]) -> str:
    return "\n\n".join(_file_section(repo, p) for p in paths) if paths else "(none)"


def _target_paths(plan_obj: Plan) -> list[str]:
    return [t["path"] for t in plan_obj["TARGET_FILES"]]


def coder_user_message(plan_obj: Plan, repo: Path) -> str:
    return "\n\n".join([
        _plan_section(plan_obj),
        "## Read-only files (do not change)\n" + _sections(repo, list(plan_obj["CONTEXT_FILES"])),
        "## Editable files\n" + _sections(repo, _target_paths(plan_obj)),
    ])


def coder_retry_message(rej: patcher.PatchRejected, previous: str, plan_obj: Plan, repo: Path,
                        editable: list[str] | None = None) -> str:
    paths = editable if editable is not None else _target_paths(plan_obj)
    head = [_plan_section(plan_obj), f"## Rejected patch\nReason: {rej.reason}"]
    if rej.block and rej.path in paths:
        return "\n\n".join([*head, f"## Rejected block\n{rej.block}",
                            "## Current content\n" + _file_section(repo, rej.path)])
    return "\n\n".join([*head, "## Previous output (truncated)\n" + runners.truncate(previous, 2000),
                        "## Editable files\n" + _sections(repo, paths)])


def test_user_message(plan_obj: Plan, repo: Path) -> str:
    return "\n\n".join([
        _plan_section(plan_obj),
        "## Test files (editable): add or update unit tests for the change\n"
        + _sections(repo, list(plan_obj["TEST_FILES"])),
        "## Read-only files (do not change)\n" + _sections(repo, list(plan_obj["CONTEXT_FILES"])),
        "## Changed files (read-only)\n" + _sections(repo, _target_paths(plan_obj)),
    ])


def test_retry_message(failure: str, plan_obj: Plan, repo: Path) -> str:
    return "\n\n".join([
        _plan_section(plan_obj),
        "## Failure (truncated)\n" + failure,
        "## Editable files\n" + _sections(repo, _target_paths(plan_obj)),
        "## Read-only test files (do not change)\n" + _sections(repo, list(plan_obj["TEST_FILES"])),
    ])


def _targeted(runner: runners.Runner, plan_obj: Plan, repo: Path) -> tuple[str, int, str]:
    outputs, status, first = [], "pass", 0
    for cmd in runner.targeted_cmds(plan_obj):
        code, out = runners.run(cmd, repo)
        outputs.append(out)
        if runner.classify(code) == "fail":
            status = "fail"
        if code != 0 and first == 0:
            first = code
    return status, first, "\n".join(outputs)


def unit_gate(args: argparse.Namespace, repo: Path, state: RunState, budget: Budget,
              plan_obj: Plan, runner: runners.Runner) -> int:
    model = os.environ["CODER_MODEL"].strip()
    targets = plan_obj["TARGET_FILES"]
    editable = {t["path"] for t in targets if not t["new"]}
    new_ok = {t["path"] for t in targets if t["new"]}
    paths = _target_paths(plan_obj)
    retries = 0
    while True:
        status, code, out = _targeted(runner, plan_obj, repo)
        if status == "pass":
            break
        if retries == 3:
            names = runners.failing_tests(out)
            raise Halt("FAILED_UNIT_TESTS", names[0] if names else f"exit {code}")
        dep = runners.missing_dependency(out, repomap.build(repo, None, config.load_ignore(repo)))
        if dep:
            raise Halt("FAILED_MISSING_DEPENDENCY", dep)
        failure = runners.truncate(out, 2000)
        text = llm.call(budget, "test", model, prompts.RETRY_SYSTEM,
                        test_retry_message(failure, plan_obj, repo), CODER_MAX_TOKENS)
        before = {p: patcher._read_lf(repo / p) if (repo / p).is_file() else None for p in paths}

        def ask_again(rej: patcher.PatchRejected, text: str = text) -> str:
            return llm.call(budget, "test", model, prompts.RETRY_SYSTEM,
                            coder_retry_message(rej, text, plan_obj, repo), CODER_MAX_TOKENS)

        patcher.apply_with_retry(repo, state, "test", text, editable, new_ok, ask_again)
        state.add_retry("test", failure,
                        patcher.unified_diff(repo, before, [repo / p for p in paths if (repo / p).is_file()]))
        retries += 1
    code, out = runners.run(runner.full_cmd(), repo)
    state.tests_passed = runners.passed_count(out)
    if runner.classify(code) == "fail":
        failing = runners.failing_tests(out)
        new = [t for t in failing if t not in state.meta["baseline_failures"]]
        if new:
            raise Halt("FAILED_REGRESSION", new[0])
        if not failing:
            raise Halt("FAILED_REGRESSION", f"exit {code}")
    return retries


def test_phase(args: argparse.Namespace, repo: Path, state: RunState, budget: Budget, plan_obj: Plan) -> None:
    model = os.environ["CODER_MODEL"].strip()
    runner = runners.detect(repo, config.load_config(repo))
    text = llm.call(budget, "test", model, prompts.CODER_SYSTEM, test_user_message(plan_obj, repo), CODER_MAX_TOKENS)
    tests = list(plan_obj["TEST_FILES"])
    editable = {p for p in tests if (repo / p).is_file()}
    new_ok = set(tests) - editable

    def ask_again(rej: patcher.PatchRejected) -> str:
        return llm.call(budget, "test", model, prompts.RETRY_SYSTEM,
                        coder_retry_message(rej, text, plan_obj, repo, editable=tests), CODER_MAX_TOKENS)

    patcher.apply_with_retry(repo, state, "test", text, editable, new_ok, ask_again)
    retries = unit_gate(args, repo, state, budget, plan_obj, runner)
    gitops.checkpoint(repo, "wip: phase-3 unit tests passing")
    print(f"tests: passing ({retries} retries)")


def uat_message(failure: str, log: str, plan_obj: Plan, repo: Path) -> str:
    return "\n\n".join([
        _plan_section(plan_obj),
        "## UAT failure\n" + failure,
        "## uat_errors.log (truncated)\n" + (log or "(empty)"),
        "## Editable files\n" + _sections(repo, _target_paths(plan_obj)),
        "## Read-only test files (do not change)\n" + _sections(repo, list(plan_obj["TEST_FILES"])),
    ])


def uat_phase(args: argparse.Namespace, repo: Path, state: RunState, budget: Budget, plan_obj: Plan) -> None:
    if args.skip_uat:
        print("uat: skipped (--skip-uat)")
        return
    model = os.environ["CODER_MODEL"].strip()
    cfg = config.load_config(repo)
    runner = runners.detect(repo, cfg)
    uat.recover_orphan(state, cfg)
    if uat.port_in_use(cfg.port):
        raise Halt("PORT_IN_USE", f"port {cfg.port} is already in use")
    server = uat.Server(cfg.server_start_cmd, cfg.port, cfg.health_url, cfg.health_timeout_s, state)
    targets = plan_obj["TARGET_FILES"]
    editable = {t["path"] for t in targets if not t["new"]}
    new_ok = {t["path"] for t in targets if t["new"]}
    paths = _target_paths(plan_obj)
    retries = 0
    try:
        while True:
            server.start()
            state.dir.mkdir(parents=True, exist_ok=True)
            log_path = state.dir / "uat_errors.log"
            log_path.write_bytes(b"")
            code, out = runners.run(runner.uat_cmd(), repo)
            if runner.classify(code, uat=True) == "pass":
                break
            if retries == 2:
                names = runners.failing_tests(out)
                raise Halt("FAILED_UAT", names[0] if names else f"exit {code}")
            server.stop()
            failure = uat.uat_failure(out)
            log_text = log_path.read_bytes().decode("utf-8", errors="replace") if log_path.is_file() else ""
            log = runners.truncate(log_text, 2000)
            text = llm.call(budget, "uat", model, prompts.RETRY_SYSTEM,
                            uat_message(failure, log, plan_obj, repo), CODER_MAX_TOKENS)
            before = {p: patcher._read_lf(repo / p) if (repo / p).is_file() else None for p in paths}

            def ask_again(rej: patcher.PatchRejected, text: str = text) -> str:
                return llm.call(budget, "uat", model, prompts.RETRY_SYSTEM,
                                coder_retry_message(rej, text, plan_obj, repo), CODER_MAX_TOKENS)

            patcher.apply_with_retry(repo, state, "uat", text, editable, new_ok, ask_again)
            state.add_retry("uat", failure,
                            patcher.unified_diff(repo, before, [repo / p for p in paths if (repo / p).is_file()]))
            unit_gate(args, repo, state, budget, plan_obj, runner)
            retries += 1
        gitops.checkpoint(repo, "wip: phase-4 uat passing")
        print(f"uat: passing ({retries} retries)")
    except KeyboardInterrupt:
        halt.ignore_interrupts()  # before the finally: the next key press must not break off server.stop()
        raise
    finally:
        server.stop()


def code_phase(args: argparse.Namespace, repo: Path, state: RunState, budget: Budget, plan_obj: Plan) -> None:
    targets = plan_obj["TARGET_FILES"]
    editable = {t["path"] for t in targets if not t["new"]}
    new_ok = {t["path"] for t in targets if t["new"]}
    model = os.environ["CODER_MODEL"].strip()
    text = llm.call(budget, "code", model, prompts.CODER_SYSTEM, coder_user_message(plan_obj, repo), CODER_MAX_TOKENS)

    def ask_again(rej: patcher.PatchRejected) -> str:
        return llm.call(budget, "code", model, prompts.RETRY_SYSTEM,
                        coder_retry_message(rej, text, plan_obj, repo), CODER_MAX_TOKENS)

    patcher.apply_with_retry(repo, state, "code", text, editable, new_ok, ask_again)
    gitops.checkpoint(repo, "wip: phase-2 code generation")
    print(f"code: patch applied ({len(targets)} file(s))")


def planner_user_message(spec: str, pitfalls: list[str], repo_map: str) -> str:
    body = "\n".join(pitfalls) if pitfalls else "(none)"
    return "\n".join([
        "## Task", spec, "",
        f"## Pitfalls (last {PITFALL_LINES} lines of .agent/pitfalls.md)", body, "",
        "## Repo map", repo_map,
    ])


def plan_phase(args: argparse.Namespace, repo: Path, state: RunState, budget: Budget) -> Plan:
    ignore = config.load_ignore(repo)
    repo_map = repomap.build(repo, args.scope, ignore)
    spec = (state.dir / "task_spec.md").read_text("utf-8", errors="replace")
    p = repo / ".agent" / "pitfalls.md"
    lines = p.read_text("utf-8", errors="replace").splitlines()[-PITFALL_LINES:] if p.is_file() else []
    text = llm.call(budget, "plan", os.environ["PLANNER_MODEL"].strip(), prompts.PLANNER_SYSTEM,
                    planner_user_message(spec, lines, repo_map), PLANNER_MAX_TOKENS)
    plan_obj = plan.validate(plan.parse(text), repo, args.scope, ignore)
    state.write_json("plan.json", dict(plan_obj))
    print(f"plan: {len(plan_obj['TARGET_FILES'])} target file(s), {len(plan_obj['TEST_FILES'])} test file(s)")
    return plan_obj


def _baseline_progress(stop: threading.Event, hint: bool) -> None:
    """Print a line every PROGRESS_INTERVAL_S until `stop` is set; with the first one also the hint, if wanted."""
    minutes = 0
    while not stop.wait(PROGRESS_INTERVAL_S):
        minutes += 1
        print(f"baseline: still running, {minutes} min", flush=True)
        if hint and minutes == 1:
            print(BASELINE_HINT, flush=True)


def init_run(args: argparse.Namespace, repo: Path, state: RunState) -> None:
    branch = gitops.current_branch(repo)
    if branch.startswith("agent/"):
        raise Halt("RUN_IN_PROGRESS", f"already on {branch}; finish or abort that run first")
    gitops.ensure_excluded(repo)
    base = gitops.head_sha(repo)
    name = _branch_name()
    state.meta = {"base_commit_sha": base, "original_branch": branch, "branch_name": name, "baseline_failures": [],
                  "total_tokens": 0, "total_cost_usd": 0.0, "server_pid": None, "retries": []}
    state.save()
    gitops.create_branch(repo, name)
    print(f"init: branch {name} (base {base[:7]})")
    spec_path = state.dir / "task_spec.md"
    if args.spec:
        spec_path.write_bytes(Path(args.spec).read_bytes())
    else:
        spec_path.write_bytes(args.prompt.encode("utf-8"))
    log = state.dir / "run_log.csv"
    if not log.exists() or log.stat().st_size == 0:
        with open(log, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_HEADER)
    if args.no_baseline:
        print("baseline: skipped")
        return
    runner = runners.detect(repo, config.load_config(repo))
    cmd = runner.full_cmd()
    enc = sys.stdout.encoding or "utf-8"  # a path the console cannot show must not end the run
    shown = subprocess.list2cmdline(cmd).encode(enc, "replace").decode(enc)
    print(f"baseline: running the full suite: {shown}", flush=True)
    stop = threading.Event()
    progress = threading.Thread(target=_baseline_progress, args=(stop, not runner.full_suite_cmd), daemon=True)
    progress.start()
    try:
        code, out = runners.run(cmd, repo)  # in the main thread, so that Ctrl-C reaches it
    finally:
        stop.set()
        progress.join()
    failing = [] if code == 0 else runners.failing_tests(out)
    if code not in (0, 5) and not failing:  # runner error (e.g. pytest not installed), not "0 failing"
        raise Halt("FAILED_TEST_RUNNER", f"baseline run exit {code} with no failing tests: {out.strip()[-200:]}")
    state.meta["baseline_failures"] = failing
    state.save()
    print(f"baseline: {len(state.meta['baseline_failures'])} failing")
