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
| Accuracy (fact-level, see method) | **96.8%** | scored by the organisers | **92.2%** |
| Status correct (`answered` / `partial` / `not_in_corpus`) | 49 / 50 | | 50 / 52 |
| Citation precision / recall vs gold documents | 0.92 / 0.98 | | 0.93 / 0.98 |
| Answers with a TigerGraph step | 50 / 50 | 50 / 50 | 52 / 52 |
| LLM calls per question | 1.44 | 1.42 | 1.67 |
| Tokens per question | 3,760 | 3,699 | 4,032 |
| Latency p50 / p95 | 2.9 s / 6.8 s | 2.8 s / 7.5 s | 6.1 s / 16.0 s |
| Cost for the set | $0.18 | $0.18 | $0.20 |

Public and hidden are the runs in [`submission/round2/`](submission/round2/)
([`metrics.json`](submission/round2/metrics.json)), one after the other with the tagged code:
`gemini-3.8-flash` plans and composes, `gemini-embedding-2` embeds, and `gemini-4-neon` grades
public accuracy. Dev ran beside the fresh questions, so its latency is not comparable.

**Model.** Since 4 December the agent plans and composes with Google's `gemini-3.8-flash`
(temperature 0, seed 2028, thinking level low) and embeds with `gemini-embedding-2`, on the
Gemini key the organisers gave every team. The first submission ran on Cohere
`command-a-03-2025`, whose trial keys then reached their monthly call limit, so that system could
no longer answer live. With the same code, three Gemini models answered the 50 public questions,
and one judge (`gemini-4-neon`) graded all four runs:

| Planner and composer | Accuracy | 95% interval | Full credit | Status | Tokens / q | Cost / 50 q |
|---|---:|---:|---:|---:|---:|---:|
| `command-a-03-2025` (first submission) | 95.0% | 89.8–98.7 | 44 | 49 / 50 | 3,790 | $0.56 |
| `gemini-3.8-flash` | 97.8% | 93.6–100 | 48 | 49 / 50 | 3,918 | $0.19 |
| `gemini-4-hydrogen` | 97.3% | 92.7–100 | 47 | 50 / 50 | 6,558 | $0.70 |
| `gemini-4-neon` | 97.6% | 93.2–100 | 48 | 50 / 50 | 6,649 | $1.46 |

The three Gemini models are within 0.5 points of each other, inside what 50 questions can tell
apart (3.9 points), so `gemini-3.8-flash` was chosen for tying the best accuracy with the fewest
tokens and the lowest cost; the Gemini 4 models also count about 75% more input tokens for the
same prompt. Graded by `command-a-03-2025`, the first submission scored 97.1%: this judge is
stricter. The comparison runs shared the machine three at a time, so their latencies are left out,
and they predate the planner fix described under the fresh questions below and the re-chunked
retrieval.

**Three pipelines, one model.** The same questions through plain RAG (the eight sections
nearest the question by embedding, one answer call), GraphRAG (the same eight seeds plus a fixed
one-hop expansion in TigerGraph: event facts and medals, LA 2028 source records with their
authority order, film credits, officeholder handovers) and the agent. All three use
`gemini-3.8-flash`, the same embeddings, the same answer prompt and the same validator, so only
how evidence is gathered differs ([`src/round2/baselines.py`](src/round2/baselines.py),
[`benchmarks/round2/pipelines/`](benchmarks/round2/pipelines/summary.md), one command:
`./run_pipelines.sh questions_public.jsonl`). The three ran back to back.

| | RAG | GraphRAG | Agentic GraphRAG |
|---|---:|---:|---:|
| Accuracy (95% interval) | **51.4%** (38.9–64.1) | **72.7%** (61.9–82.6) | **96.8%** (91.8–100.0) |
| Full-credit answers | 19 / 50 | 27 / 50 | 47 / 50 |
| Status right | 29 / 50 | 44 / 50 | 49 / 50 |
| Invented answers to `not_in_corpus` questions | 0 | 0 | 0 |
| Citation precision / recall | 0.65 / 0.60 | 0.77 / 0.72 | 0.92 / 0.98 |
| Tokens per question | 3,113 | 4,406 | 3,760 |
| Latency avg (p50 / p95) | 3.6 s (3.4 s / 4.9 s) | 4.6 s (4.5 s / 6.3 s) | 4.0 s (2.9 s / 6.8 s) |
| LLM calls / TigerGraph queries per question | 2.00 / 1.00 | 2.00 / 2.64 | 1.44 / 1.72 |
| Cost for the 50 | $0.15 | $0.20 | $0.18 |

The graph lifts plain retrieval by +21.2 points (95% interval +11.7 to +31.7), and the agent
adds +24.1 more over fixed-hop GraphRAG (+13.8 to +34.9); +45.4 points over RAG in all.
Fixed hops cannot count, compare editions or weigh a provisional source against a later ruling;
the agent's typed tools do that in GSQL and code.

**Repeatability.** [`scripts/reproduce.py`](scripts/reproduce.py) re-runs submitted questions
through the same agent and compares each new line with the submitted one; it is the check the
judges run in the live call. Re-running all 50 public questions on the tagged code:

| Reproduced | Status | TigerGraph queries (name and parameters, in order) | Citations | Answer text | Accuracy |
|---|---:|---:|---:|---:|---:|
| Submitted run vs re-run | 50 / 50 | 49 / 50 | 48 / 50 | 47 / 50 | 96.8% vs 97.5% |

Every status came back the same. Three prose answers did not: for one "why" question the planner
chose slightly different search words for the same tool and the answer was reworded, one
explanation cited another article about the same event, and one source-record answer cited one
record instead of three. The model runs at temperature 0 with a fixed seed, but its calls are not
byte-identical: the Gemini code before re-chunking reproduced 49 statuses and 48 answers, and the
Cohere system 44 answers.
[`scripts/check_submission.py`](scripts/check_submission.py) checks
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
not read credits, so it now can (dev 92.8%, public 97.1%, both graded by `command-a-03-2025` on
the Cohere system). On Gemini, after the planner fix below, dev scores 94.5% with all 52 statuses
right (graded by `gemini-4-neon`). After the re-chunked retrieval below it scores 92.2%: the
composer now answers "no" to a question asking whether two athletes are siblings, where the key
expects `not_in_corpus` (the corpus never says either way), and three prose answers lost a few
points of wording.

**180 fresh questions.** The public and dev questions were used while building, so neither shows
how STELLIUM does on questions nobody tuned it for.
[`benchmarks/round2/fresh/`](benchmarks/round2/fresh/README.md) asks the published styles about
events no public or dev question touches (event winners, medal leaders, distinct gold-winning
nations, most or fewest nations, competitor counts, and editions the corpus does not hold), with
every gold answer computed in code from the corpus by
[`scripts/build_fresh_set.py`](scripts/build_fresh_set.py). The tagged code scores **100%**
(180 of 180 statuses right, all 30 missing editions answered `not_in_corpus`). The one miss
before, the LA 2028 "B-Girls" winner, was an event stored without a gender for which the planner
had set one; it now leaves the gender empty and finds it. This set caught a Gemini habit that the
public questions never showed: the first Gemini
run scored 94.4%, because the planner added genders and words the questions never used ("mixed
Nacra 17", a men's filter for boxing light welterweight), so the event lookup found nothing. The
planner's rules now set a gender only when the question states one and keep the question's own
words for the event: fresh rose to 99.4%, dev from 90.4% to 94.5%, and every public answer stayed
the same.

The hidden set was only run at freeze and only checked for format, never read for content. It was
run five times in all, each time with the final code of that moment: the first format check found
one answer with no TigerGraph step (now a text-search fallback), and the dev-set expansion and
the live test above led to the two credits fixes. The fifth run tested a stricter status rule
(an item settled only by missing evidence is never established): public status reached 50/50, but
a re-run of the same code turned a "why" answer into `not_in_corpus`, so the rule was reverted.
The move to Gemini brought three more runs, each again checked for format only: one at the
switch, one after the planner fix above, and one after the re-chunked retrieval below, whose
files are the ones in `submission/round2/`.

**Retrieval audit and re-chunking.** A measured audit of the text side found that sections were
cut at any short line, so 668 table rows ("Rank | Gymnast | Total") became headings and split
their tables, and 26% of sections were under 100 characters (bare heading chains such as
"Heat 2"); that only the first 2,000 characters of a section were embedded, leaving 24% of the
text without a vector; and that keyword search compared accent- and dash-folded search words
with unfolded text (9 films, such as *Punch-Drunk Love*, could never be found by title), kept the
first 40 matches in alphabetical order before ranking, and fell back to the longest word of a
paraphrase ("director" matches 1,977 sections). The fix: table rows are never headings, short
sections join their neighbours (15,799 sections instead of 24,919), whole sections are embedded at
1,536 dimensions, BM25 runs inside TigerGraph over a word index, sections link to the next one in
reading order, and film and office names are matched on folded keys. Measured on the same
questions: public accuracy and every public status unchanged (96.8%), the fresh questions
100%, dev 92.2% (94.5% before, see above), tokens per question down 6% (3,760 from 4,000), and
the run's p95 latency 6.8 s (13.4 s before, partly the provider's day-to-day speed). Larger
vectors alone did not help: the right article is among the eight nearest sections for 39 of 44
answerable public questions, against 40 before; the gains are in exact-word search and in names
that used to fail.

## Architecture

```mermaid
flowchart LR
  Q[question] --> P["Planner<br/>1 LLM call<br/>tool + typed arguments"]
  P --> T{tool}
  T -->|structured| S["Installed GSQL queries<br/>+ code: filter, group,<br/>argmax with ties, distinct,<br/>absence checks"]
  T -->|text / sources| E["Installed GSQL queries<br/>gather evidence:<br/>article sections, BM25 and<br/>vector hits, evidence pack<br/>of records"]
  E --> N["Court notes (code):<br/>authority order, same UTC<br/>moment, republished data"]
  N --> C["Composer<br/>1 LLM call<br/>asked items + answer"]
  C -.->|"read next / previous<br/>section (once)"| E
  C --> V["Validator<br/>citations in evidence,<br/>numbers grounded,<br/>status from asked items"]
  S --> A[answer line + live trace]
  V --> A
  TG[(TigerGraph<br/>StelliumR2)] --- S
  TG --- E
```

31 of the 50 public questions need one LLM call (the plan); the rest need a second one to write
prose. All graph work runs in installed queries, so answering a question sends query names and
parameters only (median 11 ms per query on the local server; BM25 over the word index 17 ms,
vector search 51 ms).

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
| Every document (3,530) | sections split at headings; a table row is never a heading, a section under 200 characters joins its neighbour, a results table stays whole | `Document -HAS_SECTION→ Section -NEXT_SECTION→ Section` (reading order); each section has a 1,536-d `embedding` (HNSW, cosine) and `-HAS_WORD→ Word` edges carrying term frequencies (the BM25 index) |

Source records are read once at build time by one LLM call each (`command-a-03-2025`,
temperature 0, fixed JSON schema, cached in
[`data/round2/record_extractions.json`](data/round2/record_extractions.json) so rebuilds need no
model call). The model picks the events from the graph's own LA 2028 list,
names the athletes, the issuer kind and how final the record says it is, and every stated time.
Code then converts times to UTC, computes an authority score (finality first, issuer second,
capped for third parties, never publication time), and checks the event links against the
athletes the record names. Mentions link only to athletes the event articles already know.

Every section (title, heading and its whole text, up to 24,000 characters, which six sections
exceed) is embedded once with `gemini-embedding-2` at 1,536 dimensions, a Matryoshka prefix of
the full vector, written in Google's retrieval form (`title: … | text: …` for sections,
`task: search result | query: …` for questions), and cached by a hash of model, dimension and
text, so a rebuild of the same corpus makes no embedding call.

BM25 runs inside TigerGraph. Every section's words, folded the way names are (accents, case and
dashes removed, common words left out), are `Word` vertices joined to the section by `HAS_WORD`
edges that carry the term frequency. `bm25_sections` starts from the searched words and walks
their edges to the sections that use them, scoring BM25 (k1 1.2, b 0.75) with each word's
document frequency read as its in-degree: an index lookup, not a scan, so "Szilágyi" finds
"Szilagyi" and a rare name outweighs a common word.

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
| `explain_event` | `events`, `event_detail`, `bm25_sections`, `neighbor_sections` | the event's own sections plus sections elsewhere that name a person, ranked with BM25 |
| `search_text` | `bm25_sections`, `similar_sections`, `film_detail`, `neighbor_sections` | hybrid retrieval: BM25 over the graph's word index and the sections nearest the question in TigerGraph's HNSW vector index, fused by reciprocal rank, one copy of each text |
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
   the evidence establishes it, then answers. When a numbered passage stops before what is
   asked, it may instead ask once for the section after or before it (at most two): code
   follows `NEXT_SECTION` in the graph, places each section beside its passage, and the composer
   answers again. Code derives the status from the asked list, keeps only citations that were
   in the evidence, and rejects an answer whose numbers appear nowhere in it.

Every step is written to the trace as it runs. TigerGraph steps carry the query, parameters,
row count and the same start time as the client's query log entry.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) (installs the locked environment, Python 3.12+) and Docker
(for the local TigerGraph), or a TigerGraph Savanna workspace instead of Docker.

```bash
cp .env.example .env              # TigerGraph and Gemini keys; local Docker works as is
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
judge (`gemini-4-neon`, a different model from the one that answers) against the published
answer; a `not_in_corpus` reply to an answerable question scores 0.

## Rules we hold ourselves to

- No regex or rule reads the question: only the planner sees it. Parsing rules read corpus text.
- No question ids and no answers in the code; a test fails if a question id appears in
  `src/round2/` ([`tests/test_round2/test_boundaries.py`](tests/test_round2/test_boundaries.py)).
- The Round 2 system imports nothing from the Round 1 pipelines (same test).
- Both runs use the same code and settings: `gemini-3.8-flash` plans and composes (temperature
  0, seed 2028, thinking level low) and `gemini-embedding-2` embeds the questions.
- The Gemini key lives only in `.env`, goes to Google in a request header, and the quality gate
  fails if any `.env` secret or Google key shape appears in a tracked file or the built site
  ([`scripts/scan_secrets.py`](scripts/scan_secrets.py)).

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

- Runs are not byte-identical. A full public re-run of the tagged code reproduced 50/50
  statuses, 49/50 TigerGraph query sequences, 48/50 citation sets and 47/50 answers word for
  word.
- The composer's request to read a neighbouring section was never made in the 382 answers the
  final code produced: within the evidence budget, the text it needed was already there.
- One dev question asks whether two athletes are siblings; the composer answers "no" where the
  key expects `not_in_corpus`, because the corpus never says either way.
- Some dev questions earn partial credit: an event asked by a description instead of its name
  ("two-man 1000 m kayak sprint" for K-2 1000 m), governors asked by term dates or by a later
  office, and the bronze count of the LA 2028 men's sabre.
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
