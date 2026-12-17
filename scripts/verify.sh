#!/bin/bash

set -e

cd "$(dirname "$0")/.."

echo "== Apply Ruff formatting =="
.venv/bin/python -m ruff format app tests

echo "== Auto-fix Ruff lint issues =="
.venv/bin/python -m ruff check app tests --fix

echo "== Verify Ruff =="
.venv/bin/python -m ruff check app tests

echo "== Run test suite =="
.venv/bin/python -m pytest tests -v

echo "== Compile application and tests =="
.venv/bin/python -m compileall -q app tests

echo "== Verify Git diff whitespace =="
git diff --check

echo "== All verification steps passed =="
