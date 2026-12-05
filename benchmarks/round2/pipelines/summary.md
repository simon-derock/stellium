# Three pipelines on the 50 public questions

Same LLM in all three: gemini-3.8-flash, temperature 0, seed 2028, in all three pipelines. Same embeddings: gemini-embedding-2, 1,536 dimensions, in all three pipelines. Vector search: TigerGraph Community Edition 4.2.6 native vector search (HNSW, cosine).

| | RAG | GraphRAG | Agentic GraphRAG |
|---|---:|---:|---:|
| Accuracy (public 50) | **51.4%** | **72.7%** | **96.8%** |
| 95% interval | 38.9–64.1% | 61.9–82.6% | 91.8–100.0% |
| Full-credit answers | 19 / 50 | 27 / 50 | 47 / 50 |
| Status right (answered / partial / not_in_corpus) | 29 / 50 | 44 / 50 | 49 / 50 |
| Invented answers to not_in_corpus questions | 0 | 0 | 0 |
| Citation precision / recall | 0.65 / 0.60 | 0.77 / 0.72 | 0.92 / 0.98 |
| Tokens per question | 3,113 | 4,406 | 3,760 |
| Latency avg (s) | 3.57 | 4.64 | 3.96 |
| Latency p50 / p95 (s) | 3.4 / 4.9 | 4.5 / 6.3 | 2.9 / 6.8 |
| LLM calls per question | 2.00 | 2.00 | 1.44 |
| TigerGraph queries per question | 1.00 | 2.64 | 1.72 |
| Trace steps per question | 4.00 | 5.64 | 4.02 |
| Cost, 50 questions (USD) | 0.15 | 0.20 | 0.18 |

| Paired comparison | Accuracy gain | 95% interval | p (bootstrap) | p (McNemar) |
|---|---:|---|---:|---:|
| GraphRAG vs RAG | +21.2 pts | +11.7 to +31.7 | 0.0 | 0.021 |
| Agentic GraphRAG vs RAG | +45.4 pts | +32.5 to +58.0 | 0.0 | 0.0 |
| Agentic GraphRAG vs GraphRAG | +24.1 pts | +13.8 to +34.9 | 0.0 | 0.0 |

Accuracy method: Fact-level F1 against the published answers: structured answers are flattened into facts (each list row is one fact of all its values), so missing and extra items both cost; not_in_corpus questions score on status; free-text answers are graded by an LLM judge (gemini-4-neon) against the published answer; a not_in_corpus reply to an answerable question scores 0. Mean over the 50 public questions.
