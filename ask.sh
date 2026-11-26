#!/usr/bin/env bash
# Answer one question live and print the answer with its full trace: ./ask.sh "question"
set -euo pipefail
cd "$(dirname "$0")"
exec uv run --frozen python -m src.round2.ask "$@"
