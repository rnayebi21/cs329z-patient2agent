# Verification record

Date: 2026-12-12. The final run started 12:16:16 UTC. An earlier cold run at 12:13:46 UTC also
passed every check; it preceded only the CLI banner rename and the paper PDF refresh. Performed by the packaging assistant
(Claude Code). Logs are summarized here; the raw logs stayed in a temporary directory.

## Environment

| Item | Value |
|---|---|
| OS | macOS, Darwin 27.2.0, arm64 |
| uv | 0.13.5, installed from its PyPI wheel into an isolated temporary directory placed first on `PATH`. The machine's own uv 0.10.10 was left unchanged |
| Python | CPython 3.12.15, **downloaded by uv** into an empty `UV_PYTHON_INSTALL_DIR` |
| Package cache | Empty `UV_CACHE_DIR`. All 45 packages were downloaded from PyPI under `--locked` |
| Copy | Fresh `rsync` of this repository into a temporary directory, excluding `.git`, `.venv`, caches and `.env` |
| Shell environment | Every command ran under `env -i HOME=… PATH=… LANG=…`. No `OPENROUTER_API_KEY`, `PYTHONPATH`, `VIRTUAL_ENV` or `.env` |
| Key packages | openai-agents 0.24.0, openai 3.46.0, pydantic 2.14.3, pytest 9.1.1 (versions from `uv.lock`) |

Procedure: `FRESH_UV_DIRS=1 bash scripts/verify_fresh_copy.sh`. The script runs the README
commands in the fresh copy.

## Results (final run)

| Check | Command | Exit | Result |
|---|---|---:|---|
| uv version | `uv --version` | 0 | `uv 0.13.5` |
| No `.env`, no symlinks in copy | `find` | 0 | pass |
| Install | `uv sync --locked` | 0 | pass. 10.7 s cold, including the 23.9 MiB Python download (16.4 s in the earlier cold run) |
| Imports resolve inside the copy | `uv run --locked python -c "import patient2agent, agents ..."` | 0 | `patient2agent` loads from `<copy>/src/`. The only `.pth` entry is `<copy>/src` |
| Offline example | `uv run --locked p2a-example` | 0 | `RESULT: PASS (exit 0)`, 3/3 supported. 1.45 s wall time (0.10 s inside the example) |
| Repeat | same command | 0 | Output identical except the timing line. 0.99 s wall time |
| JSON output | `uv run --locked p2a-example --json` | 0 | `passed: true`, `mode: scripted`, `supported: 3` |
| No network in default run | `main([])` with `socket.connect` and `socket.create_connection` replaced by raising stubs | 0 | pass, no connection attempted |
| Pooled baseline rejected | `uv run --locked p2a-example --arm fixed` | 1 | 0/3 supported, `RESULT: FAIL` (intended contrast) |
| Missing key | `... --live --model openai/placeholder-model --max-dollars 0.50 --max-seconds 60` | 2 | `OPENROUTER_API_KEY is not set`, empty stdout, no scripted fallback |
| Missing model | `... --live --max-dollars 0.50 --max-seconds 60` | 2 | refused |
| Tests | `uv run --locked pytest -q` | 0 | `65 passed in 2.26s` |
| No absolute or research-checkout paths | `grep` over `src tests pyproject.toml uv.lock` | 0 | none found |

Script summary: `failures: 0`; script exit status 0.

`pytest` covers:
- the 44 original E46 tests, unchanged: oracle, isolation, scorer mutations, and all seven
  workflows on four cases;
- 21 new tests:
  - determinism, and the hidden reference staying out of every model request;
  - negative controls, and the fixed-arm rejection;
  - hosted-mode errors: missing key, missing model, non-finite or out-of-range caps, and
    unknown models;
  - the real OpenRouter adapter with a mocked catalogue and mocked HTTP transport: request
    contract, no retries, no fallback, key never printed, local-only tracing.

All tests run with network connections blocked.

## Additional checks

- **Alternate uv path.** In a separate fresh copy, with the machine's uv 0.10.10:
  `uvx --from uv==0.13.5 uv sync --locked` exited 0, and
  `uvx --from uv==0.13.5 uv run --locked p2a-example` exited 0 with `RESULT: PASS`. Plain
  `uv sync --locked` under 0.10.10 fails with the `required-version` message listed in the
  README.
- **Unedited `.env.example` copied to `.env`.** With `uv run --locked --env-file .env`,
  `p2a-example --live ...` exited 2 with the missing-key message.
- **README excerpt.** All 37 excerpt lines appear, in order, in the captured output of the
  final run.
- **Wheel.** `uv build --wheel` into a temporary directory contains exactly the copied modules
  and `patient2agent/submission/`.
- **Lint.** `ruff check .` and `ruff format --check .` pass. The copied files were already
  formatted and were not reformatted.
- **Frozen E46 consistency.** In the research checkout, before copying:
  - every copied source and test file matched its SHA-256 in E46's `config.json` freeze;
  - `make_case(8, 20261211)` reproduced the frozen task exactly;
  - `freeze_reference` reproduced the frozen `references.json` entry.

## Not performed or blocked

- **Hosted model execution: not run.** No authorization or spending cap was given for this
  task. No Patient2Agent model, provider or catalogue request was made. The hosted path is
  verified only with mocks, so hosted execution is **unverified**. Whether any model ID,
  including the paper's `openai/gpt-6.1-sol`, is currently routable was not checked.
- **The official uv installer** (`curl ... | sh`) was not executed. It would modify the
  machine's uv installation. uv 0.13.5 came from the same release on PyPI.
- **Linux and Windows** were not tested. No external CI was run.
- **Full suites** were not rerun: the full E46 suite, other studies, and real-data workflows.
  They are outside this package.
