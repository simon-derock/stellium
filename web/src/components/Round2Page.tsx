import { useEffect, useMemo, useRef, useState } from "react";
import { Wordmark } from "./Wordmark";

// The Round 2 write-up at /round2: what changed, how the agent weighs sources that disagree, the
// submitted numbers, repeatability, and every public answer with its trace. All figures come from
// /round2/data.json, which scripts/export_round2_site.py builds from the committed result files.
const REPO = "https://github.com/simon-derock/stellium";
const TREE = `${REPO}/tree/round2-submission`;

interface Step {
  step: number;
  tool: string;
  tigergraph: boolean;
  query?: string;
  params?: unknown;
  rows?: number | null;
  ms: number;
  input_tokens?: number;
  output_tokens?: number;
}

interface Row {
  qid: string;
  question: string;
  gold_status: string;
  gold_answer: unknown;
  status: string;
  answer: unknown;
  explanation: string;
  citations: string[];
  tool: string | null;
  score: number;
  status_ok: boolean;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  trace: Step[];
}

interface RunMetrics {
  questions: number;
  accuracy_pct: number | null;
  not_in_corpus_answers: number;
  tokens_per_question_avg: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
  llm_calls_per_question_avg: number;
  tigergraph_queries_per_question_avg: number;
  answers_with_tigergraph_step: number;
  total_run_time_s: number;
  cost_usd_total: number;
}

interface Data {
  metrics: { public: RunMetrics; hidden: RunMetrics };
  graded_accuracy_pct: number;
  dev: RunMetrics;
  rerun: RunMetrics;
  reproduced: Record<string, string>;
  graph: { vertices: Record<string, number>; edges: Record<string, number>; totals: { vertices: number; edges: number } };
  answers: Row[];
}

type Filter = "all" | "imperfect" | "not_in_corpus" | "records";

const SECTIONS = [
  ["results", "Results"],
  ["changed", "What changed"],
  ["how", "How it answers"],
  ["graph", "The graph"],
  ["sources", "Sources that disagree"],
  ["repeat", "Repeatability"],
  ["dev", "New questions"],
  ["answers", "Every public answer"],
  ["run", "Run it yourself"],
] as const;

const n = (value: number) => value.toLocaleString("en-US");
const s = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

function show(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 1).replace(/\n\s*/g, " ");
}

function Answer({ row }: { row: Row }) {
  const llm = row.trace.filter((step) => step.input_tokens).length;
  const graph = row.trace.filter((step) => step.tigergraph).length;
  return (
    <details className="r2-answer">
      <summary>
        <span className="r2-qid">{row.qid}</span>
        <span className="r2-question">{row.question}</span>
        <span className="r2-score" data-good={row.score >= 0.99 && row.status_ok ? "yes" : "no"}>
          {row.score.toFixed(2)}
        </span>
      </summary>
      <dl className="r2-facts">
        <dt>STELLIUM</dt>
        <dd>
          <b>{row.status}</b> · {show(row.answer)}
        </dd>
        <dt>Published</dt>
        <dd>
          <b>{row.gold_status}</b> · {show(row.gold_answer)}
        </dd>
        <dt>How</dt>
        <dd>{row.explanation}</dd>
        <dt>Cited</dt>
        <dd className="mono">{row.citations.join(", ") || "—"}</dd>
        <dt>Cost</dt>
        <dd>
          {n(row.input_tokens + row.output_tokens)} tokens · {llm} LLM call{llm === 1 ? "" : "s"} · {graph} TigerGraph{" "}
          {graph === 1 ? "query" : "queries"} · {s(row.latency_ms)} · tool <code>{row.tool}</code>
        </dd>
      </dl>
      <div className="ledger-wrap">
        <table className="ledger">
          <thead>
            <tr>
              <th>#</th>
              <th>Step</th>
              <th>TigerGraph query and parameters</th>
              <th className="num">Rows</th>
              <th className="num">Tokens</th>
              <th className="num">ms</th>
            </tr>
          </thead>
          <tbody>
            {row.trace.map((step) => (
              <tr key={step.step}>
                <td className="mono">{step.step}</td>
                <td className="mono">{step.tool}</td>
                <td className="mono r2-params">{step.tigergraph ? `${step.query} ${show(step.params)}` : ""}</td>
                <td className="num">{step.tigergraph ? (step.rows ?? "—") : ""}</td>
                <td className="num">
                  {step.input_tokens ? `${n(step.input_tokens)} / ${n(step.output_tokens ?? 0)}` : ""}
                </td>
                <td className="num">{n(step.ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

export function Round2Page() {
  const root = useRef<HTMLDivElement>(null);
  const [data, setData] = useState<Data | null>(null);
  const [failed, setFailed] = useState(false);
  const [filter, setFilter] = useState<Filter>("all");

  useEffect(() => {
    document.title = "STELLIUM · Agentic GraphRAG on TigerGraph when the sources disagree";
    fetch("/round2/data.json")
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(String(response.status)))))
      .then((body: Data) => setData(body))
      .catch(() => setFailed(true));
  }, []);

  useEffect(() => {
    // Sections rise in as they arrive, as on the other long pages.
    const scroller = root.current;
    if (!scroller || !data || !("IntersectionObserver" in window)) return;
    const sections = Array.from(scroller.querySelectorAll<HTMLElement>(".reveal"));
    const reveal = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          (entry.target as HTMLElement).dataset.shown = "true";
          reveal.unobserve(entry.target);
        }
      },
      { root: scroller, rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
    );
    sections.forEach((section) => reveal.observe(section));
    scroller.dataset.reveal = "on";
    return () => reveal.disconnect();
  }, [data]);

  const shown = useMemo(() => {
    const rows = data?.answers ?? [];
    if (filter === "imperfect") return rows.filter((row) => row.score < 0.99 || !row.status_ok);
    if (filter === "not_in_corpus") return rows.filter((row) => row.gold_status !== "answered");
    if (filter === "records") return rows.filter((row) => row.tool === "source_records");
    return rows;
  }, [data, filter]);

  const pub = data?.metrics.public;
  const hid = data?.metrics.hidden;
  const dev = data?.dev;
  const court = data?.answers.find((row) => row.qid === "r2-pub-040");
  const oneCall = data?.answers.filter((row) => row.trace.filter((step) => step.input_tokens).length === 1).length;

  return (
    <div ref={root} className="h-full overflow-y-auto bg-[color:var(--background)] text-[color:var(--foreground)]">
      <header className="mx-auto flex max-w-[52rem] items-center justify-between px-5 pt-6 md:pt-8">
        <a href="/" aria-label="STELLIUM home" className="no-underline">
          <Wordmark />
        </a>
        <nav className="flex gap-1">
          <a className="nav-cta" href="/round1">
            Round 1 archive
          </a>
          <a className="nav-cta" href={TREE} target="_blank" rel="noreferrer">
            GitHub
          </a>
        </nav>
      </header>

      <article className="prose mx-auto max-w-[52rem] px-5 pt-12 pb-24 md:pt-16">
        <div className="text-[12px] font-semibold tracking-[0.16em] text-[color:var(--accent)] uppercase">
          TigerGraph Agentic GraphRAG Hackathon 2026 · Round 2
        </div>
        <h1 className="mt-4">When the sources disagree</h1>
        <p className="lede">
          Round 2 asked for an agent that plans its own steps over TigerGraph, weighs sources that contradict each other, and
          says honestly what the corpus cannot establish. This is how STELLIUM does it, and what it scored.
        </p>
        <p className="mt-5 text-[13.5px] text-[color:var(--faint)]">Philip Simon Derock · 29 November 2026</p>

        <nav className="r2-toc" aria-label="Sections">
          {SECTIONS.map(([id, title]) => (
            <a key={id} href={`#${id}`}>
              {title}
            </a>
          ))}
        </nav>

        {failed && <p>The results file did not load. Every number on this page is also in the repository.</p>}

        {data && pub && hid && dev && (
          <>
            <section id="results" className="reveal">
              <h2>Results</h2>
              <p>
                The submitted runs, one after the other with the tagged code. Public accuracy is graded fact by fact
                against the published answers; the organisers score the hidden set.
              </p>
              <div className="ledger-wrap">
                <table className="ledger">
                  <thead>
                    <tr>
                      <th />
                      <th className="num">Public (50)</th>
                      <th className="num">Hidden (50)</th>
                      <th className="num">Dev ({dev.questions}, own)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Accuracy</td>
                      <td className="num">
                        <b>{pub.accuracy_pct}%</b>
                      </td>
                      <td className="num">scored by the organisers</td>
                      <td className="num">{dev.accuracy_pct}%</td>
                    </tr>
                    <tr>
                      <td>Answers with a TigerGraph step</td>
                      <td className="num">{pub.answers_with_tigergraph_step} / 50</td>
                      <td className="num">{hid.answers_with_tigergraph_step} / 50</td>
                      <td className="num">
                        {dev.answers_with_tigergraph_step} / {dev.questions}
                      </td>
                    </tr>
                    <tr>
                      <td>LLM calls per question</td>
                      <td className="num">{pub.llm_calls_per_question_avg}</td>
                      <td className="num">{hid.llm_calls_per_question_avg}</td>
                      <td className="num">{dev.llm_calls_per_question_avg}</td>
                    </tr>
                    <tr>
                      <td>TigerGraph queries per question</td>
                      <td className="num">{pub.tigergraph_queries_per_question_avg}</td>
                      <td className="num">{hid.tigergraph_queries_per_question_avg}</td>
                      <td className="num">{dev.tigergraph_queries_per_question_avg}</td>
                    </tr>
                    <tr>
                      <td>Tokens per question</td>
                      <td className="num">{n(Math.round(pub.tokens_per_question_avg))}</td>
                      <td className="num">{n(Math.round(hid.tokens_per_question_avg))}</td>
                      <td className="num">{n(Math.round(dev.tokens_per_question_avg))}</td>
                    </tr>
                    <tr>
                      <td>Latency p50 / p95</td>
                      <td className="num">
                        {s(pub.latency_ms_p50)} / {s(pub.latency_ms_p95)}
                      </td>
                      <td className="num">
                        {s(hid.latency_ms_p50)} / {s(hid.latency_ms_p95)}
                      </td>
                      <td className="num">
                        {s(dev.latency_ms_p50)} / {s(dev.latency_ms_p95)}
                      </td>
                    </tr>
                    <tr>
                      <td>Answered not_in_corpus</td>
                      <td className="num">{pub.not_in_corpus_answers}</td>
                      <td className="num">{hid.not_in_corpus_answers}</td>
                      <td className="num">{dev.not_in_corpus_answers}</td>
                    </tr>
                    <tr>
                      <td>Cost for the set</td>
                      <td className="num">${pub.cost_usd_total.toFixed(2)}</td>
                      <td className="num">${hid.cost_usd_total.toFixed(2)}</td>
                      <td className="num">${dev.cost_usd_total.toFixed(2)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p>
                The graph holds {n(data.graph.totals.vertices)} vertices and {n(data.graph.totals.edges)} edges, counted
                live after loading the corpus and checked against the counts built in memory.
              </p>
            </section>

            <section id="changed" className="reveal">
              <h2>What changed from Round 1</h2>
              <p>
                Round 1 was one-field lookups, and every finalist could answer them. Round 2 has 3,530 documents: Olympic
                event articles, films, politicians, and a fictional LA 2028 Games whose results arrive as short source
                records (scoreboard captures, jury decisions, schedules, bulletins, blog posts, emails). Some of those are
                provisional, out of date or simply wrong, and none of them says so about itself.
              </p>
              <p>
                Questions mix short answers, complete lists, counts, trends across Games, athlete careers, "why"
                questions, films and governors, sources that disagree, partly answerable questions, and questions the
                corpus cannot answer at all. An invented answer to one of those scores zero.
              </p>
            </section>

            <section id="how" className="reveal">
              <h2>How it answers</h2>
              <ol>
                <li>
                  <strong>Plan.</strong> One LLM call, held to a JSON schema, picks one of sixteen tools and fills typed
                  arguments. Code never reads the question's wording.
                </li>
                <li>
                  <strong>Execute.</strong> The tool runs installed GSQL queries. Counting, ranking, ties, distinct
                  nations and missing editions are done in code over the rows, so {oneCall} of the 50 public questions
                  need no second model call.
                </li>
                <li>
                  <strong>Search.</strong> Text questions use hybrid retrieval in TigerGraph: sections that mention the
                  name, and the sections nearest the question in its HNSW vector index, fused by reciprocal rank. From
                  each film section found, the search hops to the Film vertex to read its credits.
                </li>
                <li>
                  <strong>Weigh and compose.</strong> For source records, code orders the evidence by authority before
                  the composer sees it. The composer lists each thing the question asks for and whether the evidence
                  establishes it; code derives the status from that list, keeps only citations that were in the evidence,
                  and rejects numbers that appear nowhere in it.
                </li>
              </ol>
            </section>

            <section id="graph" className="reveal">
              <h2>The graph</h2>
              <p>
                <code>./build.sh corpus.jsonl</code> drops and recreates the graph, loads every document, embeds every
                section into TigerGraph's HNSW vector index, installs the queries, and proves the live counts equal the
                counts built in memory. Counts after loading the corpus:
              </p>
              <div className="r2-counts">
                {(["vertices", "edges"] as const).map((kind) => (
                  <div key={kind} className="ledger-wrap">
                    <table className="ledger">
                      <thead>
                        <tr>
                          <th>{kind === "vertices" ? "Vertex type" : "Edge type"}</th>
                          <th className="num">Count</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(data.graph[kind])
                          .sort((a, b) => b[1] - a[1])
                          .map(([name, count]) => (
                            <tr key={name}>
                              <td className="mono">{name}</td>
                              <td className="num">{n(count)}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            </section>

            <section id="sources" className="reveal">
              <h2>Sources that disagree</h2>
              <p>
                Each LA 2028 record becomes a <code>SourceRecord</code> vertex with its publisher, publication time in UTC,
                issuer kind, finality and an authority score. Authority is finality first and issuer second, never
                publication time: a blog post written after a jury decision is still a blog post. Code then adds court
                notes before the composer reads anything: records that state the same moment in different time zones
                (18:30 PDT is 01:30 UTC the next day, not a delay), and records whose data copies an earlier record's
                (a republished provisional capture is still provisional).
              </p>
              {court && (
                <>
                  <p>
                    One public example: <em>{court.question}</em>
                  </p>
                  <pre>
                    <code>{show(court.answer)}</code>
                  </pre>
                </>
              )}
            </section>

            <section id="repeat" className="reveal">
              <h2>Repeatability</h2>
              <p>
                Judges re-run submitted questions in the live call. <code>scripts/reproduce.py</code> does the same: it
                re-runs questions through the agent and compares each new line with the submitted one. All 50 public
                questions, re-run on the tagged code:
              </p>
              <div className="ledger-wrap">
                <table className="ledger">
                  <thead>
                    <tr>
                      <th>Status</th>
                      <th>TigerGraph queries</th>
                      <th>Citations</th>
                      <th>Answer text</th>
                      <th>Accuracy</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>{data.reproduced.status}</td>
                      <td>{data.reproduced.graph_queries}</td>
                      <td>{data.reproduced.citations}</td>
                      <td>{data.reproduced.answer}</td>
                      <td>
                        {pub.accuracy_pct}% → {data.rerun.accuracy_pct}%
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p>
                The answers that differ are prose, reworded with the same facts. The model runs at temperature 0 with a
                fixed seed, but its wording is not byte-identical between calls.
              </p>
            </section>

            <section id="dev" className="reveal">
              <h2>Questions it has never seen</h2>
              <p>
                Judges ask new questions live, so the public set alone says little. I wrote a {dev.questions}-question dev
                set from the corpus. The last 22 ask the way a person would: films described by their plot ("the 1993
                comedy where a TV weatherman relives the same day"), a writer's other film and its composer, paraphrased
                medals, and traps: the Titanic is mentioned in 33 articles, but none says who scored it.
              </p>
              <p>
                Those 22 first scored about 72%. Film credits lived only in each article's infobox, which section text
                leaves out, and one long passage could push the right film out of the evidence. Film vertices now keep
                their credits, text search reads them, and every passage gets a fair share of the evidence. The dev set
                rose from 86.8% to {dev.accuracy_pct}% with the public score unchanged. Still missed: a kayak event asked
                as "two-man 1000 m kayak sprint", and a governor asked by dates alone.
              </p>
            </section>

            <section id="answers" className="reveal">
              <h2>Every public answer</h2>
              <p>
                The submitted answer, the published one, the grade, and the full trace. Hidden answers are in the
                repository; they are scored by the organisers.
              </p>
              <div className="r2-filters" role="group" aria-label="Filter answers">
                {(
                  [
                    ["all", "All 50"],
                    ["imperfect", "Below full marks"],
                    ["not_in_corpus", "Partial or not in corpus"],
                    ["records", "Source records"],
                  ] as [Filter, string][]
                ).map(([id, label]) => (
                  <button key={id} type="button" aria-pressed={filter === id} onClick={() => setFilter(id)}>
                    {label}
                  </button>
                ))}
              </div>
              {shown.map((row) => (
                <Answer key={row.qid} row={row} />
              ))}
            </section>

            <section id="run" className="reveal">
              <h2>Run it yourself</h2>
              <pre>
                <code>{`cp .env.example .env
./build.sh corpus.jsonl
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl
./ask.sh "Was the LA 2028 men's triathlon final held at the time on the ticket email?"
uv run python -m scripts.reproduce submission/round2/answers_hidden.jsonl questions_hidden.jsonl r2-003`}</code>
              </pre>
              <p>
                The code, answers, metrics, query logs and graph counts are at the{" "}
                <a href={TREE} target="_blank" rel="noreferrer">
                  <code>round2-submission</code>
                </a>{" "}
                tag.
              </p>
            </section>
          </>
        )}

        <footer className="r2-footer">
          <a href={REPO} target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
          <a href="/round1">Round 1 console (archive)</a>
          <a href="/blog">Round 1 write-up</a>
          <a href="https://philipsimonderock.com" target="_blank" rel="noreferrer">
            Built by Philip Simon Derock
          </a>
        </footer>
      </article>
    </div>
  );
}
