"""Precondition checks for `code-runner run` (UC-01) and the session (UC-08), with its first-run setup."""

import argparse
import getpass
import os
import re
import sys
from pathlib import Path

from code_runner import config, gitops, runners
from code_runner.halt import PreconditionError
from code_runner.patcher import is_protected

SERVICES: dict[str, tuple[str, str]] = {  # choice: (default model, address)
    "1": ("glm-4.6", "https://api.z.ai/api/paas/v4"),
    "2": ("deepseek-flash", "https://api.deepseek.com"),
    "3": ("gpt-4o-mini", ""),
    "4": ("", ""),
}


def _ask(prompt: str, secret: bool = False) -> str | None:
    """One stripped answer; None at end of input or when it holds a control character (a failed paste)."""
    try:
        answer = (getpass.getpass(prompt) if secret and sys.stdin.isatty() else input(prompt)).strip()
    except EOFError:
        print()
        return None
    return answer if answer.isprintable() else None


def first_run(settings: Path) -> bool:
    """Ask for the service, the model and the key and write the user settings file (UC-08, First-run setup).
    False: stopped, nothing written. Ctrl-C at a question ends the program with exit code 1."""
    if os.environ.get("TERM_PROGRAM") == "mintty" and not sys.stdin.isatty():  # input() would show the key
        print("no settings yet; this window would show the key as you type it, "
              "so start the setup with: winpty code-runner", flush=True)
        return False
    try:
        print(f"no settings yet; set up now (saved in {settings})\n1) GLM (z.ai)\n2) DeepSeek\n3) OpenAI\n"
              "4) other OpenAI-compatible service")
        choice = _ask("choose 1-4 (Enter to stop): ")
        if choice not in SERVICES:
            return False
        default, address = SERVICES[choice]
        if choice == "4":
            address = _ask("address (https://...): ")
            if not address or not address.startswith(("http://", "https://")):
                return False
        answer = _ask(f"model [{default}]: " if default else "model: ")
        model = answer or default
        if answer is None or not model:
            return False
        key = _ask("API key: ", secret=True)
        if not key:
            return False
    except KeyboardInterrupt:
        print("\ninterrupted: nothing was saved")
        raise SystemExit(1) from None
    if not model.startswith("openai/"):
        model = f"openai/{model}"
    base = f"OPENAI_API_BASE={address}\n" if address else ""
    try:
        settings.parent.mkdir(parents=True, exist_ok=True)
        # "x" never overwrites a file; 0o600 because the file holds a key
        with open(settings, "x", encoding="utf-8", newline="\n", opener=lambda p, f: os.open(p, f, 0o600)) as file:
            file.write(f"CODER_MODEL={model}\n{base}OPENAI_API_KEY={key}\n")
    except OSError as err:
        raise PreconditionError(f"cannot write {settings}: {err.strerror}") from None
    print(f"saved {settings}")
    return True


def unknown_model(model: str) -> str:
    """The error text for a name whose provider litellm cannot tell, else ""."""
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    try:
        litellm.get_llm_provider(model)
    except Exception:  # noqa: BLE001 - any failure means the provider is unknown
        return (f"unknown model: {model} (provider not recognised); write the name as <provider>/<model>, "
                "for example openai/gpt-4o-mini")
    return ""


def check_chat(args: argparse.Namespace, cwd: Path) -> tuple[Path, str]:
    """Chat preconditions (UC-08); returns (root, model). Only first_run writes a file."""
    if not gitops.is_git_repo(cwd):
        raise PreconditionError(f'not a git repository: {cwd}; run "git init" in your project folder, then start again')
    root = gitops.repo_root(cwd)
    settings = config.settings_path(root)
    in_repo = settings == root / ".env"
    if not settings.is_file() and not first_run(settings):
        raise PreconditionError(f".env file is missing; create {settings} with the lines CODER_MODEL=<model name> "
                                "and OPENAI_API_KEY=<your key> (or the key your provider needs)")
    if in_repo and not gitops.is_ignored(root, ".env"):
        raise PreconditionError(".env is not git-ignored; add the line .env to .gitignore "
                                '(if Git already tracks the file, also run "git rm --cached .env")')
    try:
        if in_repo:
            config.load_env(root)
        else:
            config.load_user_env()
    except (OSError, ValueError):  # ValueError: not UTF-8, or a null character in a value
        raise PreconditionError(f"cannot read {settings}; save it as plain text with UTF-8 encoding") from None
    candidates = (
        (getattr(args, "model", None) or "").strip(),
        os.environ.get("CHAT_MODEL", "").strip(),
        os.environ.get("CODER_MODEL", "").strip(),
    )
    model = next((m for m in candidates if m), "")
    if not model:
        raise PreconditionError("CODER_MODEL or CHAT_MODEL is missing in .env; "
                                f"add the line CODER_MODEL=<model name> to {settings}")
    try:
        config.load_config(root)
    except PreconditionError as err:
        raise PreconditionError(f"{err}; correct that file, then start again") from None
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    missing = litellm.validate_environment(model=model)["missing_keys"]
    if missing:
        lines = ", ".join(f"{name}=<value>" for name in missing)
        raise PreconditionError(f"API key missing: {', '.join(missing)} (needed by {model}); add {lines} to {settings}")
    problem = unknown_model(model)
    if problem:
        raise PreconditionError(f"{problem} (--model, or CHAT_MODEL or CODER_MODEL in {settings})")
    return root, model


def _protected_only(text: str, repo: Path) -> list[str]:
    """The protected files the task names, in order; empty when it names none, or also names another existing file."""
    root = os.path.abspath(repo)
    found: dict[str, None] = {}
    # the root may hold spaces, which split() would break: write every full path below it as "./..." first
    below = r"[\\/]".join(map(re.escape, re.split(r"[\\/]", root.rstrip("\\/")))) + r"[\\/]"
    text = re.sub(r"(?<![\w.\\/-])" + below, "./", text, flags=re.IGNORECASE if os.name == "nt" else 0)
    for word in text.split():
        # the whole word (a path may hold brackets), then its parts without quotes, brackets, commas and "::test_x"
        for name in (word, *re.findall(r"[\w./\\~@+$#%-]+", word)):
            name = name.replace("\\", "/").rstrip(".:")
            if name.startswith("//"):  # a URL or a network path: never look it up
                continue
            path = os.path.abspath(os.path.join(root, name))
            if not os.path.isfile(path):
                continue
            try:
                rel = Path(path).relative_to(root).as_posix()
            except ValueError:  # an existing file outside the repository is not protected
                return []
            if not is_protected(rel):
                return []
            found[rel] = None
    return list(found)


def check(args: argparse.Namespace, repo: Path) -> None:
    """Raise PreconditionError for the first failed precondition. Writes no file.
    Side effect allowed: config.load_env puts .env values into os.environ."""
    text = args.prompt or ""
    if args.spec:
        spec = Path(args.spec)
        if not spec.exists():
            raise PreconditionError(f"spec file not found: {args.spec}")
        try:
            text = spec.read_bytes().decode("utf-8-sig", errors="replace")
        except OSError:
            raise PreconditionError(f"cannot read spec file: {args.spec}") from None
    if not gitops.is_git_repo(repo):
        raise PreconditionError(f"not a git repository: {repo}")
    if not (repo / ".env").is_file():
        raise PreconditionError(".env file is missing")
    if not gitops.is_ignored(repo, ".env"):
        raise PreconditionError(".env is not git-ignored")
    if gitops.status_dirty(repo):
        raise PreconditionError("working tree is dirty; commit or stash your changes first")
    config.load_env(repo)
    models = []
    for key in ("PLANNER_MODEL", "CODER_MODEL"):
        value = os.environ.get(key, "").strip()
        if value == "":
            raise PreconditionError(f"{key} is missing in .env")
        models.append(value)
    cfg = config.load_config(repo)
    if not args.skip_uat:
        cfg.require_uat()
    runners.detect(repo, cfg)
    names = _protected_only(text, repo)
    if names:
        raise PreconditionError(f"the task names only {', '.join(names)}, which code-runner never edits; "
                                "if other code must change so that it passes, name that file in the task too")
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    for model in models:
        missing = litellm.validate_environment(model=model)["missing_keys"]
        if missing:
            raise PreconditionError(f"API key missing: {', '.join(missing)} (needed by {model})")
