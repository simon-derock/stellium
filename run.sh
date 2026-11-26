#!/usr/bin/env bash
# One-command Round 2 run: ./run.sh questions.jsonl answers.jsonl
# Answers every question with the same agent and settings. Writes the answer file, and the
# TigerGraph query log for this run under logs/ next to it.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -ne 2 || ! -f "$1" ]]; then
  echo "usage: ./run.sh questions.jsonl answers.jsonl" >&2
  exit 2
fi
questions="$(realpath "$1")"
answers="$(realpath -m "$2")"
exec uv run --frozen python -m src.round2.run "$questions" "$answers"
