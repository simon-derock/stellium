#!/usr/bin/env bash
# One-command Round 2 build: ./build.sh path/to/corpus.jsonl
# Installs the locked environment, starts the local TigerGraph container when TG_HOST points at
# this machine, then rebuilds the graph and writes submission/round2/graph_counts.json.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: ./build.sh path/to/corpus.jsonl" >&2
  exit 2
fi
corpus="$(realpath "$1")"
# --inexact installs the locked runtime without removing developer tools already present.
uv sync --locked --inexact --quiet
host="${TG_HOST:-$(uv run --frozen python -c 'import dotenv, os; dotenv.load_dotenv(".env"); print(os.environ.get("TG_HOST", ""))')}"
case "$host" in
  http://127.0.0.1* | http://localhost*) docker compose up -d tigergraph ;;
esac
exec uv run --frozen python -m src.round2.build "$corpus"
