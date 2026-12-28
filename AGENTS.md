# Knights-Agent

Use Python 3.11, as in the Dockerfile.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The interactive `knights` harness stores provider keys in the OS keychain through `knights setup`
or `knights config add` (which reads the key from stdin). Do not put provider keys in project files.
For the separate web app and batch CLI, supply `OPENROUTER_API_KEY` through the process environment.
Run the web app with
`uvicorn app.main:app --reload` or the CLI with `python -m app.cli "your task"`.

Run tests from the repository root with `python -m pytest -v`.

For the interactive terminal, install with `python -m pip install -e .`,
then run `knights setup` and run `knights` from the target directory.

The `knights` harness lives in `app/harness/`; its tests are `tests/test_harness.py`.
`app/terminal.py` is the older loop and is no longer the `knights` command.

## Language and secret handling

- New code must be written in Rust or Python only.
- Never print, log, expose, or commit API keys or other secrets.
