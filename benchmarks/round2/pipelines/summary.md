# Three pipelines on the 50 public questions

Same LLM in all three: gemini-3.8-flash, temperature 0, seed 2028, in all three pipelines. Same embeddings: gemini-embedding-2, 512 dimensions, in all three pipelines. Vector search: TigerGraph Community Edition 4.2.6 native vector search (HNSW, cosine).

| | RAG | GraphRAG | Agentic GraphRAG |
|---|---:|---:|---:|
| Accuracy (public 50) | **50.3%** | **74.4%** | **96.8%** |
| 95% interval | 37.4–63.4% | 63.8–84.4% | 91.8–100.0% |
| Full-credit answers | 21 / 50 | 29 / 50 | 47 / 50 |
| Status right (answered / partial / not_in_corpus) | 27 / 50 | 45 / 50 | 49 / 50 |
| Invented answers to not_in_corpus questions | 0 | 0 | 0 |
| Citation precision / recall | 0.74 / 0.67 | 0.76 / 0.72 | 0.93 / 1.00 |
| Tokens per question | 3,094 | 4,388 | 4,000 |
| Latency avg (s) | 4.55 | 5.05 | 4.99 |
| Latency p50 / p95 (s) | 3.9 / 7.8 | 4.5 / 9.5 | 3.3 / 13.4 |
| LLM calls per question | 2.00 | 2.00 | 1.44 |
| TigerGraph queries per question | 1.00 | 2.52 | 1.88 |
| Trace steps per question | 4.00 | 5.52 | 4.18 |
| Cost, 50 questions (USD) | 0.15 | 0.20 | 0.19 |

| Paired comparison | Accuracy gain | 95% interval | p (bootstrap) | p (McNemar) |
|---|---:|---|---:|---:|
| GraphRAG vs RAG | +24.1 pts | +14.2 to +34.7 | 0.0 | 0.021 |
| Agentic GraphRAG vs RAG | +46.5 pts | +33.3 to +59.5 | 0.0 | 0.0 |
| Agentic GraphRAG vs GraphRAG | +22.4 pts | +12.1 to +33.2 | 0.0 | 0.0 |

Accuracy method: Fact-level F1 against the published answers: structured answers are flattened into facts (each list row is one fact of all its values), so missing and extra items both cost; not_in_corpus questions score on status; free-text answers are graded by an LLM judge (gemini-4-neon) against the published answer; a not_in_corpus reply to an answerable question scores 0. Mean over the 50 public questions.
