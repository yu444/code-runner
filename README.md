# code-runner

A small coding agent for your console. It works with your own API key and any OpenAI-compatible model, also low-cost
ones such as GLM, DeepSeek or Qwen.

- **Interactive:** type `code-runner` in a Git repository and say what you want in plain words. It reads the code,
  shows each change as a diff and asks before it edits a file or runs a shell command. Tests run without asking.
  `/diff`, `/undo`, `/test` and `/commit` keep you in control.
- **One task, no questions:** `code-runner run --prompt "fix add"` plans the change, writes the code, runs the unit
  tests (and optionally a check against the running app) and leaves one commit on its own branch. This mode does not ask
  before it changes files, runs tests or commits.

It is developed and tested on Windows with Python 3.11. It is not a sandbox (see the end of this page).

## Install

You need Git and Python 3.11. One line installs the `code-runner` command:

```powershell
py -3.11 -m pip install "git+https://github.com/yu444/code-runner"
```

With `pipx`: `pipx install "git+https://github.com/yu444/code-runner"`. Then type `code-runner` in any Git
repository. The first start asks for your model service and API key and saves them; you can also write the settings file
yourself. [The quickstart](docs/quickstart.md) shows both (about 3 minutes).

To work on code-runner itself, clone it and install it in a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e .
```

## Usage

```
code-runner run (--spec FILE | --prompt TEXT) [--scope DIR] [--no-baseline] [--skip-uat]
                [--max-cost USD] [--max-tokens N]
code-runner abort
code-runner --help
code-runner --version
```

| Flag / command | Meaning |
|---|---|
| `--spec FILE` | Read the task from a spec file (exactly one of `--spec` / `--prompt`) |
| `--prompt TEXT` | Give the task as text (exactly one of `--spec` / `--prompt`) |
| `--scope DIR` | Limit changes to a path prefix from the repo root (whole-segment match) |
| `--no-baseline` | Skip the baseline test run before changing code |
| `--skip-uat` | Skip the UAT step (server start and health check) |
| `--max-cost USD` | Cost limit, a number greater than 0; default `0.50` |
| `--max-tokens N` | Token limit, an integer greater than 0; default `300000` |
| `abort` | Abort the run in progress and restore the repository |
| `--version` | Print the version |

## Interactive mode (code-runner chat)

Start a chat session in the repository with `code-runner` (no arguments) or `code-runner chat`. On Windows,
`code-runner.cmd` in this repository starts the program from any folder and passes its arguments.

```
code-runner chat [--continue | --resume] [--model NAME] [--max-cost USD] [--max-tokens N]
```

| Flag | Meaning |
|---|---|
| `--continue` | Continue the most recent session |
| `--resume` | Pick a saved session to resume |
| `--model NAME` | Model for this session |
| `--max-cost USD` | Session cost limit; default `5.00` |
| `--max-tokens N` | Session token limit; default `2000000` |

The model comes from `CHAT_MODEL`, else `CODER_MODEL` in `.env`; `PLANNER_MODEL` is not needed.

| Input | Meaning |
|---|---|
| `/help` | show this list |
| `/exit` | save the session and leave |
| `/quit` | same as /exit |
| `/new` | save this session and start a new one |
| `/clear` | same as /new |
| `/compact` | replace older messages with a summary |
| `/model` | show or change the model |
| `/cost` | show tokens and cost (session, program run, last request, remaining) |
| `/init` | generate AGENT.md from the repository |
| `/resume` | resume a saved session |
| `/diff` | show the changes made in this session |
| `/test` | run the tests (or one target) and show the result |
| `/undo` | revert the last request that changed files |
| `/commit` | commit the session's changes (empty message offers generate) |
| `/retry` | send the last request again |
| `/limit` | show or change the session limits |
| `/plan` | toggle plan mode (read-only tools; go to implement) |
| `/permissions` | show or change the permission mode and allow list |
| `@path` | attach a file's content to the request |
| `!command` | run a shell command yourself and show its output |

The words `help`, `?`, `exit` and `quit` alone on a line work like `/help` and `/exit`.

Permission modes: `ask` (default: file edits and shell commands ask first; tests run without asking),
`accept-edits` (file edits are allowed, shell commands still ask) and `plan` (no edits or shell commands; tests can still
run). The one-shot `code-runner run` mode does not ask. Answer a permission question with `y` (yes), `n` (no),
`a` (always, for this session) or `e` (edit the instruction).

A failed tool call prints `failed: <reason>` under its tool line.

`AGENT.md` in the repository root is read at session start; `/init` generates it.

Interactive mode keys in `.agent/config.toml`: `permission_mode`, `allow_commands`, `deny_commands`,
`command_timeout_s` (default `120`).

Colours are off with `NO_COLOR=1` or `FORCE_COLOR=0`, when output is not a terminal, or when the terminal is very
narrow. In PowerShell:

```powershell
$env:NO_COLOR='1'
code-runner
```

Sessions are stored in `.agent_run/chat/`. A session without a request is not saved.

Interactive mode is not a sandbox: commands and tests run with your privileges.

## `.env`

Put a `.env` file in the target repository root with `KEY=VALUE` lines:

- `PLANNER_MODEL`, `CODER_MODEL` — model names, e.g. `openai/gpt-4o-mini`.
- The provider key, e.g. `OPENAI_API_KEY`.
- Optional `OPENAI_API_BASE` for an OpenAI-compatible endpoint.

An interactive session in a repository without `.env` reads `~/.code-runner/.env` (on Windows
`%USERPROFILE%\.code-runner\.env`), in the same format. If that file does not exist either, the session asks for the
settings and writes it. When the repository has a `.env`, only that file is used. `code-runner run` always needs the repository `.env`.

The repository `.env` must be git-ignored. Values already in the environment win over both files. In PowerShell set one
with:

```powershell
$env:OPENAI_API_KEY='sk-...'
code-runner run --prompt "fix add" --skip-uat
```

Without `--skip-uat` the repo needs `.agent/config.toml` (see below).

## `.agent/config.toml`

| Key | Meaning |
|---|---|
| `unit_test_cmd` | Replaces the targeted test command; the test files are appended to it (.NET: one test class per call). It does not change the baseline |
| `full_suite_cmd` | Replaces the full-suite command, used for the baseline and for the regression check after the change |
| `server_start_cmd` | Command that starts the app for UAT |
| `health_url` | URL polled until the app is ready |
| `port` | Port the app listens on (1-65535) |
| `health_timeout_s` | Seconds to wait for `health_url`; default `60` |

`server_start_cmd`, `health_url` and `port` are required unless `--skip-uat` is given.

## Exit codes

- `0` — run finished, or abort done (including "nothing to abort").
- `1` — the run halted with a halt status, or you stopped it with Ctrl-C (`INTERRUPTED`).
- `2` — precondition error (one `error: <problem>` line on stderr, no state change).

## Not a sandbox

code-runner runs tests on model-written code with your privileges. It is not a sandbox: use a container or VM
for untrusted repositories.

## Licence

MIT, see `LICENSE`.
