#!/usr/bin/env bash
# The three-pipeline comparison on the public questions, with one LLM for all three:
#   ./run_pipelines.sh questions_public.jsonl
# Runs the RAG and GraphRAG baselines (src/round2/baselines.py) and scores them next to the
# agent's submitted answers. Writes benchmarks/round2/pipelines/{rag,graphrag}/ (answers and
# TigerGraph query logs) and benchmarks/round2/pipelines/summary.{json,md}.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: ./run_pipelines.sh questions_public.jsonl" >&2
  exit 2
fi
questions="$(realpath "$1")"
out=benchmarks/round2/pipelines
for pipeline in rag graphrag; do
  uv run --frozen python -m src.round2.baselines "$pipeline" "$questions" "$out/$pipeline/answers_public.jsonl"
done
uv run --frozen python -m scripts.compare_pipelines "$questions" "$out" \
  rag="$out/rag/answers_public.jsonl" graphrag="$out/graphrag/answers_public.jsonl" \
  agentic=submission/round2/answers_public.jsonl --judge
