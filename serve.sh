#!/usr/bin/env bash
# The STELLIUM console with the live agent: ./serve.sh, then open http://127.0.0.1:8710
# Builds the site once if needed (Node 20+), then answers new questions against the TigerGraph
# in .env with the same agent and settings as ./run.sh. Live queries log to logs/.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f web/dist/index.html ]]; then
  (cd web && npm ci --silent && npm run build --silent)
fi
exec uv run --frozen python -m src.round2.serve "$@"
