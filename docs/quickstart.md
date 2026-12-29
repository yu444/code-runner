# Quickstart

code-runner is a coding agent for your console. You type what you want in plain language. In chat it asks before it changes a
file or runs a shell command; tests run without asking. The one-shot `code-runner run` mode does not ask.

You need Windows, Git, Python 3.11 and an API key from a model provider. All commands below are for PowerShell.

## 1. Install (once)

```powershell
py -3.11 -m pip install "git+https://github.com/yu444/code-runner"
```

If you have a copy of the code-runner folder instead, install from it (`py -3.11 -m venv .venv`, then
`.venv\Scripts\python -m pip install -e .`) and start with its `code-runner.cmd` in step 3.

## 2. Settings (once)

You can skip this: the first start (step 3) asks for these and saves them. To write the file yourself:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.code-runner"
New-Item -ItemType File "$env:USERPROFILE\.code-runner\.env"
notepad "$env:USERPROFILE\.code-runner\.env"
```

Put these three lines in the file and save it. This example uses the GLM model:

```
CODER_MODEL=openai/glm-4.6
OPENAI_API_BASE=https://api.z.ai/api/paas/v4
OPENAI_API_KEY=<your key>
```

A project that has its own `.env` file uses that file instead.

## 3. Start

Go to your project and start the program. Run `git init` only if the project is not a Git repository yet.

```powershell
cd C:\path\to\your-project
git init
code-runner
```

The first start can take about a minute. Then type a request, for example `explain what this project does`.

## 4. Everyday commands

| Type | What it does |
|---|---|
| `/diff` | Show the changes of this session |
| `/undo` | Take back the last request that changed files |
| `/test` | Run the tests |
| `/commit` | Save the changes in Git |
| `/help` | Show all commands |
| `/exit` | Save the session and leave |

To continue the last session, add `--continue` to the start command. If a start fails, the error line says what to do next.
