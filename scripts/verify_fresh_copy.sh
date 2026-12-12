#!/usr/bin/env bash
# Replay the README quick start in a fresh temporary copy of this repository.
#
# The copy excludes .git, .venv, caches and any .env file. Commands run under `env -i`
# with only HOME, PATH and LANG, so no API key, PYTHONPATH or VIRTUAL_ENV is inherited.
# Set FRESH_UV_DIRS=1 to also use an empty uv cache and an empty managed-Python
# directory (forces dependency and Python downloads). No hosted model is called.
#
# Usage: bash scripts/verify_fresh_copy.sh [WORK_DIR]
set -uo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${1:-$(mktemp -d)}"
REPO="$WORK/repo"
mkdir -p "$WORK"
rsync -a --exclude .git --exclude .venv --exclude __pycache__ --exclude .pytest_cache \
  --exclude .ruff_cache --include .env.example --exclude '.env' --exclude '.env.*' \
  "$SRC/" "$REPO/"

EXTRA=()
if [[ "${FRESH_UV_DIRS:-0}" == "1" ]]; then
  mkdir -p "$WORK/uv-cache" "$WORK/uv-python"
  EXTRA=(UV_CACHE_DIR="$WORK/uv-cache" UV_PYTHON_INSTALL_DIR="$WORK/uv-python")
fi
clean() { env -i HOME="$HOME" PATH="$PATH" LANG="${LANG:-C.UTF-8}" "${EXTRA[@]}" "$@"; }

failures=0
check() {  # check NAME EXPECTED_EXIT ACTUAL_EXIT [extra condition result 0/1]
  local name="$1" want="$2" got="$3" extra="${4:-0}"
  if [[ "$got" == "$want" && "$extra" == "0" ]]; then
    echo "CHECK $name: PASS (exit $got)"
  else
    echo "CHECK $name: FAIL (exit $got, expected $want)"
    failures=$((failures + 1))
  fi
}
seconds() { python3 -c 'import sys,time; print(f"{time.time()-float(sys.argv[1]):.2f}")' "$1"; }

cd "$REPO" || exit 1
echo "work copy: $REPO"
uvv="$(clean uv --version)"; echo "uv: $uvv"
[[ "$uvv" == "uv 0.13.5"* ]]; check "uv is 0.13.5" 0 $?
echo "os: $(uname -srm)"
test ! -e .env; check "no .env in copy" 0 $?
test -z "$(find . -path ./.venv -prune -o -type l -print)"; check "no symlinks in copy" 0 $?

t=$(python3 -c 'import time; print(time.time())')
clean uv sync --locked > "$WORK/sync.log" 2>&1; code=$?
check "uv sync --locked" 0 $code
echo "  sync seconds: $(seconds "$t")"

clean uv run --locked python -c 'import sys, patient2agent, agents, pydantic
print(sys.version.split()[0]); print(patient2agent.__file__); print(agents.__file__)
print(pydantic.VERSION)' > "$WORK/paths.txt" 2>&1; code=$?
grep -q "^$REPO/src/patient2agent/__init__.py$" "$WORK/paths.txt"; inside=$?
check "imports resolve inside the copy" 0 $code $inside
sed 's/^/  /' "$WORK/paths.txt"
for pth in .venv/lib/python3.12/site-packages/*.pth; do echo "  pth: $(cat "$pth")"; done

for run in 1 2; do
  t=$(python3 -c 'import time; print(time.time())')
  clean uv run --locked p2a-example > "$WORK/example$run.txt" 2>&1; code=$?
  echo "  example run $run wall seconds: $(seconds "$t")"
  tail -1 "$WORK/example$run.txt" | grep -q '^RESULT: PASS (exit 0)$'; passed=$?
  check "p2a-example run $run" 0 $code $passed
done
grep -v -e 'Example time' -e '^  start-up' "$WORK/example1.txt" > "$WORK/a.txt"
grep -v -e 'Example time' -e '^  start-up' "$WORK/example2.txt" > "$WORK/b.txt"
cmp -s "$WORK/a.txt" "$WORK/b.txt"; check "repeat output identical (except timing)" 0 $?

clean uv run --locked p2a-example --json > "$WORK/example.json" 2>&1; code=$?
python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))
assert r["passed"] and r["mode"]=="scripted" and r["verification"]["supported"]==3' \
  "$WORK/example.json"; check "p2a-example --json" 0 $code $?

clean uv run --locked python - > "$WORK/nonet.txt" 2>&1 <<'PY'
import socket

def blocked(*args, **kwargs):
    raise RuntimeError("network attempted")

socket.socket.connect = blocked
socket.create_connection = blocked
from patient2agent.submission.example import main

raise SystemExit(main([]))
PY
check "default run with sockets blocked in-process" 0 $?

clean uv run --locked p2a-example --arm fixed > "$WORK/fixed.txt" 2>&1
check "pooled baseline rejected (--arm fixed)" 1 $?

clean uv run --locked p2a-example --live --model openai/placeholder-model \
  --max-dollars 0.50 --max-seconds 60 > "$WORK/nokey.out" 2> "$WORK/nokey.err"; code=$?
grep -q "OPENROUTER_API_KEY is not set" "$WORK/nokey.err" && ! test -s "$WORK/nokey.out"
check "hosted mode without key stops (no fallback)" 2 $code $?

clean uv run --locked p2a-example --live --max-dollars 0.50 --max-seconds 60 \
  > /dev/null 2> "$WORK/nomodel.err"
check "hosted mode without --model refused" 2 $?

clean uv run --locked pytest -q > "$WORK/pytest.txt" 2>&1; code=$?
check "pytest" 0 $code
tail -1 "$WORK/pytest.txt" | sed 's/^/  /'

! grep -rIl -e '/Users/' -e 'patient2agent/src' src tests pyproject.toml uv.lock >/dev/null
check "no absolute or research-checkout paths in code/config" 0 $?

echo "logs: $WORK"
echo "failures: $failures"
exit $((failures > 0))
