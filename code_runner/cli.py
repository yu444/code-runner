"""Command-line entry point for code-runner."""

import argparse
import math
import sys
from pathlib import Path

from code_runner import __version__, chat, halt, pipeline, preflight
from code_runner.halt import PreconditionError


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that raises PreconditionError instead of printing usage and exiting."""

    def error(self, message: str):  # type: ignore[override]
        raise PreconditionError(message)


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("--max-cost must be a number greater than 0")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value <= 0:
        raise argparse.ArgumentTypeError("--max-tokens must be an integer greater than 0")
    return value


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the HLD 4.1 command line."""
    parser = _Parser(prog="code-runner", description="Coding agent for your console")
    parser.add_argument("--version", action="version", version=f"code-runner {__version__}",
                        help="show the version and exit")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser, metavar="COMMAND",
                                help="one of these (default: chat)")

    run = sub.add_parser("run", help="run one task and commit the result")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", metavar="FILE", help="read the task from this file")
    source.add_argument("--prompt", metavar="TEXT", help="the task as text")
    run.add_argument("--scope", metavar="DIR", help="change only files under this folder")
    run.add_argument("--no-baseline", action="store_true", help="skip the test run before the change")
    run.add_argument("--skip-uat", action="store_true", help="skip the check against the running app")
    run.add_argument("--max-cost", metavar="USD", type=_positive_float, default=0.50,
                     help="cost limit in US dollars (default: 0.50)")
    run.add_argument("--max-tokens", metavar="N", type=_positive_int, default=300000,
                     help="token limit (default: 300000)")

    sub.add_parser("abort", help="abort the run in progress")

    chat_p = sub.add_parser("chat", help="interactive session (default)")
    chat_p.add_argument("--resume", action="store_true", help="choose a saved session to continue")
    chat_p.add_argument("--continue", action="store_true", dest="continue_",
                        help="continue the latest saved session")
    chat_p.add_argument("--model", metavar="NAME", default=None, help="model for this session")
    chat_p.add_argument("--max-cost", metavar="USD", type=_positive_float, default=5.00,
                        help="session cost limit in US dollars (default: 5.00)")
    chat_p.add_argument("--max-tokens", metavar="N", type=_positive_int, default=2000000,
                        help="session token limit (default: 2000000)")

    if not argv or argv[0] not in ("run", "abort", "chat", "-h", "--help", "--version"):
        argv = ["chat", *argv]
    return parser.parse_args(argv)


def _preflight(args: argparse.Namespace, repo: Path) -> None:
    """preflight.check; an interrupt that a loading library turned into another error, or hid, still counts (P-125)."""
    try:
        preflight.check(args, repo)
    except Exception:
        if not halt.interrupted:
            raise
    if halt.interrupted:
        raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the exit code."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = parse_args(argv)
    except PreconditionError as e:
        hint = "" if argv[:1] in (["run"], ["abort"]) else '; run "code-runner chat --help" to see the options'
        print(f"error: {e}{hint}", file=sys.stderr)
        return 2
    if args.command == "run":
        halt.install_interrupt_handler()
        repo = Path.cwd()
        try:
            _preflight(args, repo)
            return pipeline.run(args, repo)
        except PreconditionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            halt.ignore_interrupts()
            print("interrupted: nothing was changed")
            return 1
    if args.command == "chat":
        return chat.main(args)
    return halt.abort_run(Path.cwd())
