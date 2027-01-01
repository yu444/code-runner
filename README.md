# code-runner

A small coding agent for your console. You say what you want in plain words; it shows each change as a diff,
asks before it edits a file or runs a shell command, runs your tests, and commits when you say so.

- **Price:** Free and open source (MIT, see `LICENSE`). You pay only your model provider, with your own API key. Any OpenAI-compatible
  model works, also low-cost ones such as GLM, DeepSeek or Qwen.
- **Spending limits, on by default:** interactive 5.00 USD and 2,000,000 tokens per session; `code-runner run`
  0.50 USD and 300,000 tokens. For a model whose price is not known to the program (GLM-4.6 is one), only the token
  limit applies.
- **Tested on:** Windows 11 with Python 3.11. Not tested on Linux or macOS.
- **Not a sandbox:** commands and tests run with your privileges.

![A recorded session: request, diff, approval, test, commit](docs/session.gif)

The same session as text, shortened (`...` marks cut lines). It was recorded with GLM-4.6 on a small demo
repository on 24 December 2026:

```text
> fix the add function
read src/calc.py
read tests/unit/test_calc.py
...
edit src/calc.py
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,5 +1,3 @@
 def add(a, b):
-    if a is None or b is None:
-        return 0
     return a + b
 
Allow? [y]es / [n]o / [a]lways this session / [e]dit instruction y
test
exit 0: pass
0 failed, 1 passed
...
done: files changed 1, tests run 2, tokens 9937, cost unknown
> /commit fix add
 M src/calc.py
committed 7b31c7a
```

## Install

You need Git and Python 3.11. One line installs the `code-runner` command:

```powershell
py -3.11 -m pip install "git+https://github.com/yu444/code-runner"
```

With `pipx`: `pipx install "git+https://github.com/yu444/code-runner"`. Then type `code-runner` in any Git
repository. The first start asks for your model service and API key and saves them; you can also write the settings file
yourself. If a Git Bash window says that it would show the key, start with `winpty code-runner` instead.
[The quickstart](docs/quickstart.md) shows both (about 3 minutes).

To work on code-runner itself, clone it and install it in a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e .
```

## Use

```
code-runner                                  interactive session in the current Git repository
code-runner run --prompt "fix add" --skip-uat    one task, one commit on its own branch
```

In a session: `/diff`, `/test`, `/undo`, `/commit`, `/help`. **`code-runner run` does not ask** before it changes
files, runs tests or commits, and it never edits files under `tests/uat/`, `.git/` or `.agent/`, nor dependency
manifests.

All flags, commands, settings and exit codes: [docs/reference.md](docs/reference.md).

## Not a sandbox

code-runner runs tests on model-written code with your privileges. It is not a sandbox: use a container or VM
for untrusted repositories. Settings are read from `.env` and `.agent/config.toml`.

## Licence

MIT, see `LICENSE`.
