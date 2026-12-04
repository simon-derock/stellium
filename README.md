<div align="center">

# STELLIUM

**Agentic GraphRAG on TigerGraph where every answer is a proof.**

[![CI](https://github.com/simon-derock/stellium/actions/workflows/ci.yml/badge.svg)](https://github.com/simon-derock/stellium/actions)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![TigerGraph](https://img.shields.io/badge/TigerGraph-4.2.6-orange)
![Typed](https://img.shields.io/badge/mypy-strict-blue)
![License](https://img.shields.io/badge/license-MIT-green)

TigerGraph Agentic GraphRAG Hackathon 2026, Round 2 · Built by Philip Simon Derock

**[stellium.philipsimonderock.com](https://stellium.philipsimonderock.com)**: the graph console, replaying every recorded answer with its TigerGraph trace · [write-up](https://stellium.philipsimonderock.com/round2)

</div>

<p align="center"><img src="docs/images/round2-ask.gif" alt="The STELLIUM console: the graph forms, a question is typed, the agent answers Sven Kramer with its trace (plan, one TigerGraph medals query, a match in code), and the camera moves to the cited event and its editions" width="100%"></p>

<p align="center"><img src="docs/images/round2-sources.gif" alt="A question about LA 2028 sources that disagree: the agent reads the event's evidence pack from TigerGraph, answers from the most authoritative records, and the Sources view shows every LA 2028 record linked to its publisher and the events it reports on" width="100%"></p>

---

## The idea

A Round 2 question is rarely a lookup. It asks for a list that must be complete, a count with
its winner, a trend with its peak and low point, or which of several disagreeing sources to
trust and as of when. STELLIUM treats every question as a set of facts to **prove from the graph**:

- each fact is either **filled** from TigerGraph rows (which carry the documents they came from),
  **proven absent** by a query that finds nothing, or **not established** by any source;
- `status` follows from that: all established is `answered`, some is `partial`, none is
  `not_in_corpus`;
- `citations` are the documents of the rows that survive into the answer, not everything read;
- the LLM plans the lookup and, for prose answers only, writes from the evidence the graph
  returned. It never supplies a value: a validator rejects any number that no evidence states.

## Results

| | Public (50) | Hidden (50) | Dev (52, own) |
|---|---:|---:|---:|
| Accuracy (fact-level, see method) | **97.1%** | scored by the organisers | **92.8%** |
| Status correct (`answered` / `partial` / `not_in_corpus`) | 49 / 50 | | 51 / 52 |
| Citation precision / recall vs gold documents | 0.97 / 0.95 | | 0.97 / 0.93 |
| Answers with a TigerGraph step | 50 / 50 | 50 / 50 | 52 / 52 |
| LLM calls per question | 1.42 | 1.42 | 1.71 |
| Tokens per question | 3,790 | 3,711 | 4,066 |
| Latency p50 / p95 | 3.1 s / 7.2 s | 4.3 s / 9.2 s | 4.9 s / 8.3 s |
| Cost for the set | $0.56 | $0.55 | $0.63 |

Public and hidden are the submitted runs ([`metrics.json`](submission/round2/metrics.json)), one
after the other with the tagged code.

**Repeatability.** [`scripts/reproduce.py`](scripts/reproduce.py) re-runs submitted questions
through the same agent and compares each new line with the submitted one; it is the check the
judges run in the live call. Re-running all 50 public questions on the tagged code:

| Reproduced | Status | TigerGraph queries (name and parameters, in order) | Citations | Answer text | Accuracy |
|---|---:|---:|---:|---:|---:|
| Submitted run vs re-run | 50 / 50 | 49 / 50 | 49 / 50 | 44 / 50 | 97.1% vs 96.8% |

The answers that differ are prose ones, reworded with the same facts ("2028-07-24 05:15 UTC"
against "05:15 UTC on 24 July 2028"): the model runs at temperature 0 with a fixed seed, but its
wording is not byte-identical between calls. Across all public runs of the final code accuracy
stayed within 96.8–97.1%. [`scripts/check_submission.py`](scripts/check_submission.py) checks
both answer files, the query logs and `metrics.json` against every format rule in the brief.

**Dev set.** [`benchmarks/round2/dev_questions.jsonl`](benchmarks/round2/dev_questions.jsonl) was
written from the corpus to test generalisation. Its first 30 questions cover other sports,
athletes, films and governors, and the eight LA 2028 source-record scenarios that no public
question touches (badge counts vs starters, projected vs certified splits, a nationality transfer
after the Games, a legacy feed that holds one bronze, a time zone mistaken for a delay, a closed
equipment query, an unrecorded family relationship, a heat-moved final with a stale ticket email).
The other 22 ask the way a person would in the live call: films described by their plot ("the
1993 comedy where a TV weatherman relives the same day"), two-hop questions (the screenwriter of
one film -> that writer's other film -> its composer), paraphrased medals and successions, and honesty traps
(the Titanic is mentioned in 33 articles, but none states who scored it). Those 22 first scored
about 72%: film credits lived only in the infobox, which section text leaves out, and one long
passage could push the right film out of the evidence. Film vertices now keep their credits and
text search reads them for every film it lands on, and each passage gets a fair share of the
evidence budget; dev rose from 86.8% to 92.2% with public unchanged. A live test in the console
then asked "Who composed the music for Gattaca?": a named film goes to `film_facts`, which could
not read credits, so it now can (dev 92.8%, public 97.1%). Still missed: a kayak event asked as
"two-man 1000 m kayak sprint", and one governor asked by dates alone.

**180 fresh questions.** The public and dev questions were used while building, so neither shows
how STELLIUM does on questions nobody tuned it for.
[`benchmarks/round2/fresh/`](benchmarks/round2/fresh/README.md) asks the published styles about
events no public or dev question touches (event winners, medal leaders, distinct gold-winning
nations, most or fewest nations, competitor counts, and editions the corpus does not hold), with
every gold answer computed in code from the corpus by
[`scripts/build_fresh_set.py`](scripts/build_fresh_set.py). The submitted code scored **99.4%**
(95% interval 98.3–100), with 179 of 180 statuses right and all 30 missing editions answered
`not_in_corpus`. The one miss asks for the LA 2028 "B-Girls" winner, an event stored without a
gender.

The hidden set was only run at freeze and only checked for format, never read for content. It was
run five times in all, each time with the final code of that moment: the first format check found
one answer with no TigerGraph step (now a text-search fallback), and the dev-set expansion and
the live test above led to the two credits fixes. The fifth run tested a stricter status rule
(an item settled only by missing evidence is never established): public status reached 50/50, but
a re-run of the same code turned a "why" answer into `not_in_corpus`, so the rule was reverted
and the fourth run's files are the submission.

## Architecture

```mermaid
flowchart LR
  Q[question] --> P["Planner<br/>1 LLM call<br/>tool + typed arguments"]
  P --> T{tool}
  T -->|structured| S["Installed GSQL queries<br/>+ code: filter, group,<br/>argmax with ties, distinct,<br/>absence checks"]
  T -->|text / sources| E["Installed GSQL queries<br/>gather evidence:<br/>article sections, passages,<br/>evidence pack of records"]
  E --> N["Court notes (code):<br/>authority order, same UTC<br/>moment, republished data"]
  N --> C["Composer<br/>1 LLM call<br/>asked items + answer"]
  C --> V["Validator<br/>citations in evidence,<br/>numbers grounded,<br/>status from asked items"]
  S --> A[answer line + live trace]
  V --> A
  TG[(TigerGraph<br/>StelliumR2)] --- S
  TG --- E
```

31 of the 50 public questions need one LLM call (the plan); the rest need a second one to write
prose. All graph work runs in installed queries, so answering a question sends query names and
parameters only (4–25 ms per query on the local server).

### How documents become graph data

`./build.sh corpus.jsonl` rebuilds the graph from scratch (drop, create, load, install) and
proves the live vertex and edge counts equal the counts built in memory before it writes
[`submission/round2/graph_counts.json`](submission/round2/graph_counts.json).

| Document | Parser (corpus text only) | Becomes |
|---|---|---|
| Olympic event articles (2,750) | title facets, infobox medals (shared bronzes, team fields, nation-only fields, unawarded medals), participation counts, LA 2028 result tables, titled sections | `Event` → `Games`, `Sport`, `EventSeries`, `Venue`; `Athlete -WON→ Event` (individual medals only); `Noc -MEDAL_FOR→ Event` (every medal); `ResultRow` |
| Films (549) | directors, release year, budget and gross as ranges with currency, and the infobox credits (writers, cast, music, cinematography, editing) as text | `Film`, `Person -DIRECTED→ Film` |
| Officeholders (73) | numbered term groups, ordinals ("69th and 71st"), inherited offices flagged | `OfficeTerm`, `Person -HELD→ OfficeTerm`, `Person -SUCCEEDED→ Person` |
| LA 2028 source records (39) | `Source:` and `Published:` lines with zone → UTC | `SourceRecord -PUBLISHED_BY→ Source`, `-ABOUT→ Event`, `-MENTIONS→ Athlete` |
| Every document (3,530) | sections split at headings | `Document -HAS_SECTION→ Section`, each section with a 512-d `embedding` (HNSW, cosine) |

Source records are read once at build time by one LLM call each (temperature 0, fixed JSON
schema, cached in [`data/round2/record_extractions.json`](data/round2/record_extractions.json)
so rebuilds need no model call). The model picks the events from the graph's own LA 2028 list,
names the athletes, the issuer kind and how final the record says it is, and every stated time.
Code then converts times to UTC, computes an authority score (finality first, issuer second,
capped for third parties, never publication time), and checks the event links against the
athletes the record names. Mentions link only to athletes the event articles already know.

Every section (title, heading and the first 2,000 characters) is embedded once with Cohere
`embed-v4.0` at 512 dimensions, a Matryoshka prefix of the full vector, and cached by a hash of
the text, so a rebuild of the same corpus makes no embedding call.

The schema is declared once in [`src/round2/schema.py`](src/round2/schema.py) and that one
declaration renders the GSQL, validates every upserted row and lists the counted types.

### The tools

| Tool | Installed queries | What code does with the rows |
|---|---|---|
| `nation_medal_leader`, `distinct_medal_nations`, `events_won_by_nation`, `repeat_winners` | `medals` | count by nation with ties, distinct nations, a nation's wins, the same athlete winning one event series in several Games |
| `event_winners` | `medals`, `games_list` | strict event matching per edition; requested years missing from the corpus become `not_in_corpus` items (`partial`) |
| `participation_trend`, `extreme_event`, `event_fact` | `events` | per-edition values with highest and lowest; extremes with coverage reported; one stated fact |
| `athlete_medals` | `lookup`, `athlete_record` | careers from individual medal edges; a lone surname resolves only when unique |
| `films_by_director`, `film_facts` | `lookup`, `films_of`, `film_detail` | year and money filters, including gross-to-budget ratios; a film with no article goes to text search |
| `succession`, `office_holders` | `lookup`, `succession`, `office_terms` | predecessor/successor paths walked hop by hop, preferring offices the page states; holders by year |
| `explain_event` | `events`, `event_detail`, `passages` | the event's own sections plus passages elsewhere that mention a name, ranked with BM25 |
| `search_text` | `passages`, `similar_sections`, `film_detail` | hybrid retrieval: sections that literally mention the name (BM25) and the sections nearest the question in TigerGraph's HNSW vector index, fused by reciprocal rank |
| `source_records` | `events`, `lookup`, `evidence_pack` | the event article and every linked record, most authoritative first, an optional as-of cut-off, court notes |

Event matching is strict on gender and every number (`+100 kg` is not `100 kg`, `4 × 100` is
not `4 × 400`), and loose on wording (`10 m` = `10 metre`, a mountain bike race is Cycling's
`Women's cross-country`). A near miss becomes "no such event", never someone else's medal.

### How the agent decides what to do next

1. **Plan.** One LLM call, held to a JSON schema, picks one tool and fills typed arguments. Its
   prompt lists the tools, the sports read from the graph and examples written about sports,
   people and films that no public question mentions.
2. **Execute.** The tool runs its installed queries. Structured tools finish here, with no
   second LLM call. A film without its own article, or a plan missing the name its tool needs
   (so the tool cannot query the graph), falls back to hybrid text search. Text search hops from
   the sections it finds to their Film vertices to read each film's credits; text hits on
   source records hop through `ABOUT` edges to the full evidence pack of their event.
3. **Weigh.** For records, code computes court notes: the authority order, records stating the
   same moment in different zones (18:30 PDT and 01:30 UTC the next day), and records whose data
   copies an earlier record's data (a republished capture is still the provisional capture).
4. **Compose and validate.** The composer lists each thing the question asks for and whether
   the evidence establishes it, then answers. Code derives the status from that list, keeps only
   citations that were in the evidence, and rejects an answer whose numbers appear nowhere in
   it.

Every step is written to the trace as it runs. TigerGraph steps carry the query, parameters,
row count and the same start time as the client's query log entry.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) (installs the locked environment, Python 3.12+) and Docker
(for the local TigerGraph), or a TigerGraph Savanna workspace instead of Docker.

```bash
cp .env.example .env              # TigerGraph and Cohere keys; local Docker works as is
./build.sh corpus.jsonl            # ~5 min: graph, queries, verified counts
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl
./ask.sh "Was the LA 2028 men's triathlon final held at the time on the ticket email?"
./serve.sh                         # the graph console at http://127.0.0.1:8710, answering live
uv run python -m src.round2.evaluate --public answers_public.jsonl \
    --gold questions_public.jsonl --hidden answers_hidden.jsonl --judge \
    --metrics submission/round2/metrics.json
```

`./build.sh` starts the pinned TigerGraph 4.2.6 container (`docker-compose.yml`, the same
release as Savanna) when `TG_HOST` points at this machine; with a Savanna workspace in `.env`
the same commands run against the cloud. Dependencies are locked in `uv.lock`. Each run writes
its TigerGraph query log to `logs/` next to the answer file.

## Submission

| Item | Where |
|---|---|
| Answers | [`submission/round2/answers_public.jsonl`](submission/round2/answers_public.jsonl), [`submission/round2/answers_hidden.jsonl`](submission/round2/answers_hidden.jsonl) |
| Metrics | [`submission/round2/metrics.json`](submission/round2/metrics.json) |
| TigerGraph query logs | [`submission/round2/logs/`](submission/round2/logs/) |
| Graph counts | [`submission/round2/graph_counts.json`](submission/round2/graph_counts.json) |
| Code | tag `round2-submission` |

**Accuracy method.** Fact-level F1 against the published answers: a structured answer is
flattened into facts (each list row is one fact made of all its values), so missing and extra
items both cost; `not_in_corpus` questions score on status; prose answers are graded by an LLM
judge against the published answer; a `not_in_corpus` reply to an answerable question scores 0.

## Rules we hold ourselves to

- No regex or rule reads the question: only the planner sees it. Parsing rules read corpus text.
- No question ids and no answers in the code; a test fails if a question id appears in
  `src/round2/` ([`tests/test_round2/test_boundaries.py`](tests/test_round2/test_boundaries.py)).
- The Round 2 system imports nothing from the Round 1 pipelines (same test).
- Both runs use the same code and settings: temperature 0, seed 2028, `command-a-03-2025`.

## Engineering

- `src/round2/`: 31 modules, strict mypy, ruff, vulture and bandit clean;
  `tests/test_round2/`: 226 tests, including scripted TigerGraph and LLM stubs for every tool.
- Hybrid retrieval was measured on 10 probe questions worded unlike the corpus (6 answerable,
  4 not in the corpus): literal search alone 50%, hybrid 86.7%, with all 4 unanswerable ones
  still `not_in_corpus`; public and dev were unchanged within run-to-run variance.
- Experiments that did not ship, measured on public and dev: optional planner arguments
  (−10 points: the model drops ones it needs), a compressed planner prompt (−4 to −8),
  `command-r-08-2024` as planner (−6, and slower). Court notes computed in code added +3 to +8.

## Limitations

- Prose answers vary in wording between runs. A full public re-run reproduced 50/50 statuses,
  49/50 TigerGraph query sequences, 49/50 citation sets and 44/50 answers word for word.
- Two dev questions still miss: an event asked by a description instead of its name ("two-man
  1000 m kayak sprint" for K-2 1000 m), and a governor asked by term dates alone.
- Team medals in flattened infobox fields are credited to the nation, never to an athlete.
- One public question (r2-pub-048) is still answered where the key expects `partial`.

## Repository layout

| Path | What it is |
|---|---|
| `build.sh`, `run.sh`, `ask.sh`, `serve.sh` | build the graph, answer a question file, ask one question with its trace, serve the console with the live agent |
| [`src/round2/`](src/round2/) | the Round 2 system: parsers, schema, loader, installed queries, tools, planner, composer, validator, traces, metrics |
| [`tests/test_round2/`](tests/test_round2/) | unit and boundary tests with scripted TigerGraph and LLM stubs |
| [`submission/round2/`](submission/round2/) | the submitted answers, metrics, query logs and graph counts |
| [`benchmarks/round2/`](benchmarks/round2/) | the dev set and its results, the public re-run used for repeatability, and the 180 fresh questions (`fresh/`) |
| [`scripts/`](scripts/) | `check_submission.py`, `reproduce.py`, `export_round2_site.py`, `eval_stats.py` (bootstrap intervals, paired tests), `build_fresh_set.py` (and Round 1 tools) |
| [`data/round2/`](data/round2/) | build caches: source-record extractions and section embeddings, so a rebuild needs no model call |
| [`web/`](web/) | the graph console: the canvas is projected in the browser from the graph data `./build.sh` loads; hosted, it replays the recorded runs; beside TigerGraph (`./serve.sh`) it answers live |

Round 1 (submitted 3 October 2026) is archived: its code is under `src/` outside `src/round2/`,
its write-up is [`docs/round1/README.md`](docs/round1/README.md), and its code is tagged
`round1-final`.

## License

MIT
