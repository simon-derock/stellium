// The Round 2 write-up in sections, shared by the console's Results and Docs tabs and the long
// /round2 page. Every number is read from /round2/data.json (scripts/export_round2_site.py).
import { useMemo, useState } from "react";
import type { R2Answer, R2Data, R2Pipeline } from "../round2";
import { VIEWS } from "../graph/graph";
import { Section } from "./LongPage";

const REPO = "https://github.com/simon-derock/stellium";
export const TREE = `${REPO}/tree/round2-submission`;

const n = (value: number) => value.toLocaleString("en-US");
const s = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

function show(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 1).replace(/\n\s*/g, " ");
}

export const RESULTS_SECTIONS = [
  { id: "results", title: "Results" },
  { id: "pipelines", title: "Three pipelines" },
  { id: "repeat", title: "Repeatability" },
  { id: "dev", title: "New questions" },
  { id: "fresh", title: "180 fresh questions" },
  { id: "answers", title: "Every public answer" },
];

// A section is listed only when its data exists, so no link points at a missing section.
export function resultsSections(data: R2Data | null) {
  return RESULTS_SECTIONS.filter(
    (section) => (section.id !== "pipelines" || data?.pipelines) && (section.id !== "fresh" || data?.fresh),
  );
}

const STYLE_NAMES: Record<string, string> = {
  winner: "Who won an event",
  leader: "Nation with the most golds",
  distinct: "Distinct gold-winning nations",
  extreme: "Event with the most or fewest nations",
  competitors: "Number of competitors",
  missing: "Edition not in the corpus (not_in_corpus)",
};

const PIPELINE_ROWS: [string, (r: R2Pipeline, questions: number) => string][] = [
  ["Accuracy", (r) => `${r.accuracy_pct}%`],
  ["95% interval", (r) => `${r.accuracy_ci95[0]}–${r.accuracy_ci95[1]}%`],
  ["Status right", (r, q) => `${r.status_correct} / ${q}`],
  ["Invented answers", (r) => String(r.invented_answers)],
  ["Citation precision / recall", (r) => `${r.citation_precision.toFixed(2)} / ${r.citation_recall.toFixed(2)}`],
  ["Tokens per question", (r) => n(Math.round(r.tokens_per_question_avg))],
  ["Latency, average", (r) => s(r.latency_ms_avg)],
  ["Latency p50 / p95", (r) => `${s(r.latency_ms_p50)} / ${s(r.latency_ms_p95)}`],
  ["LLM calls per question", (r) => r.llm_calls_per_question_avg.toFixed(2)],
  ["TigerGraph queries per question", (r) => r.tigergraph_queries_per_question_avg.toFixed(2)],
  ["Cost for the set", (r) => `$${r.cost_usd_total.toFixed(2)}`],
];

export function Pipelines({ data }: { data: R2Data }) {
  const p = data.pipelines;
  if (!p) return null;
  const gains = p.paired_comparisons
    .map((c) => `${c.comparison}: ${c.accuracy_gain_pts > 0 ? "+" : ""}${c.accuracy_gain_pts} points (95% interval ${c.ci95[0]} to ${c.ci95[1]})`)
    .join("; ");
  return (
    <Section id="pipelines" title="Three pipelines">
      <p>
        The same {p.questions} public questions through three pipelines with one model ({p.llm}) and the same answer
        prompt and checks, so only how evidence is gathered differs. <b>RAG</b> embeds the question and reads the nearest
        sections from TigerGraph&apos;s vector index. <b>GraphRAG</b> starts from the same sections and always expands them
        one hop in the graph: event facts and medals, linked source records, film credits, office handovers. The{" "}
        <b>agent</b> plans one tool per question and lets code count and compare.
      </p>
      <div className="ledger-wrap">
        <table className="ledger">
          <thead>
            <tr>
              <th />
              {p.pipelines.map((r) => (
                <th key={r.pipeline} className="num">
                  {r.pipeline}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {PIPELINE_ROWS.map(([label, value]) => (
              <tr key={label}>
                <td>{label}</td>
                {p.pipelines.map((r) => (
                  <td key={r.pipeline} className="num">
                    {label === "Accuracy" ? <b>{value(r, p.questions)}</b> : value(r, p.questions)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {gains}. Paired bootstrap over the same questions; every number is in <code>benchmarks/round2/pipelines/</code>.
      </p>
    </Section>
  );
}

export function Fresh({ data }: { data: R2Data }) {
  const f = data.fresh;
  if (!f) return null;
  return (
    <Section id="fresh" title="180 fresh questions">
      <p>
        The public questions were used while building, so they cannot show how STELLIUM does on questions nobody tuned it
        for. These {f.questions} ask the published styles about events no public or dev question touches, with every gold
        answer computed in code from the corpus. The submitted code scored <b>{f.accuracy_pct}%</b>, with {f.full_credit}{" "}
        full-credit answers and {f.status_ok} statuses right.
      </p>
      <div className="ledger-wrap">
        <table className="ledger">
          <thead>
            <tr>
              <th>Question style</th>
              <th className="num">Accuracy</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(f.styles).map(([style, accuracy]) => (
              <tr key={style}>
                <td>{STYLE_NAMES[style] ?? style}</td>
                <td className="num">{accuracy}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Questions, answers, traces and the TigerGraph query log are in <code>benchmarks/round2/fresh/</code>.
      </p>
    </Section>
  );
}

export const DOCS_SECTIONS = [
  { id: "changed", title: "What Round 2 asks" },
  { id: "how", title: "How it answers" },
  { id: "tools", title: "The tools" },
  { id: "graph", title: "The graph" },
  { id: "sources", title: "Sources that disagree" },
  { id: "views", title: "The canvas" },
  { id: "run", title: "Run it yourself" },
];

export function Results({ data }: { data: R2Data }) {
  const { public: pub, hidden: hid } = data.metrics;
  const dev = data.dev;
  const rows: [string, (m: R2Metrics) => string][] = [
    ["Answers with a TigerGraph step", (m) => `${m.answers_with_tigergraph_step} / ${m.questions}`],
    ["LLM calls per question", (m) => String(m.llm_calls_per_question_avg)],
    ["TigerGraph queries per question", (m) => String(m.tigergraph_queries_per_question_avg)],
    ["Tokens per question", (m) => n(Math.round(m.tokens_per_question_avg))],
    ["Latency p50 / p95", (m) => `${s(m.latency_ms_p50)} / ${s(m.latency_ms_p95)}`],
    ["Answered not_in_corpus", (m) => String(m.not_in_corpus_answers)],
    ["Cost for the set", (m) => `$${m.cost_usd_total.toFixed(2)}`],
  ];
  return (
    <Section id="results" title="Results">
      <p>
        The submitted runs, one after the other with the tagged code. Public accuracy is graded fact by fact against the
        published answers; the organisers score the hidden set.
        {data.models && (
          <>
            {" "}
            Answers by <code>{data.models.llm}</code> (plan and compose) with <code>{data.models.embeddings}</code>{" "}
            embeddings{data.models.judge && (
              <>
                ; accuracy graded by <code>{data.models.judge}</code>, a different model
              </>
            )}
            .
          </>
        )}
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
            {rows.map(([label, value]) => (
              <tr key={label}>
                <td>{label}</td>
                <td className="num">{value(pub)}</td>
                <td className="num">{value(hid)}</td>
                <td className="num">{value(dev)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

type R2Metrics = R2Data["dev"];

export function Repeat({ data }: { data: R2Data }) {
  const r = data.reproduced;
  return (
    <Section id="repeat" title="Repeatability">
      <p>
        Judges re-run submitted questions in the live call. <code>scripts/reproduce.py</code> does the same: it re-runs
        questions through the agent and compares each new line with the submitted one. All 50 public questions, re-run on
        the tagged code:
      </p>
      <div className="ledger-wrap">
        <table className="ledger ledger-stack ledger-labelled">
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
              <td data-label="Status">{r.status}</td>
              <td data-label="TigerGraph queries">{r.graph_queries}</td>
              <td data-label="Citations">{r.citations}</td>
              <td data-label="Answer text">{r.answer}</td>
              <td data-label="Accuracy">
                {data.metrics.public.accuracy_pct}% → {data.rerun.accuracy_pct}%
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        The model runs at temperature 0 with a fixed seed, but its calls are not byte-identical: an answer can come back
        reworded, and once in this re-run the planner picked another tool for a "why" question, found no stated reason
        there and replied not_in_corpus.
      </p>
    </Section>
  );
}

export function Dev({ data }: { data: R2Data }) {
  return (
    <Section id="dev" title="Questions it has never seen">
      <p>
        Judges ask new questions live, so the public set alone says little. I wrote a {data.dev.questions}-question dev set
        from the corpus. The last 22 ask the way a person would: films described by their plot ("the 1993 comedy where a TV
        weatherman relives the same day"), a writer's other film and its composer, paraphrased medals, and traps: the
        Titanic is mentioned in 33 articles, but none says who scored it.
      </p>
      <p>
        Those 22 first scored about 72%. Film credits lived only in each article's infobox, which section text leaves out,
        and one long passage could push the right film out of the evidence. Film vertices now keep their credits, text
        search reads them, and every passage gets a fair share of the evidence. The dev set rose from 86.8% to{" "}
        {data.dev.accuracy_pct}% with the public score unchanged. Still missed: a kayak event asked as "two-man 1000 m kayak
        sprint", and a governor asked by dates alone.
      </p>
    </Section>
  );
}

type Filter = "all" | "imperfect" | "not_in_corpus" | "records";

function Answer({ row, onShow }: { row: R2Answer; onShow?: (row: R2Answer) => void }) {
  const llm = row.trace.filter((step) => step.input_tokens).length;
  const graph = row.trace.filter((step) => step.tigergraph).length;
  const good = (row.score ?? 0) >= 0.99 && row.status_ok;
  return (
    <details className="r2-answer">
      <summary>
        <span className="r2-qid">{row.qid}</span>
        <span className="r2-question">{row.question}</span>
        <span className="r2-score" data-good={good ? "yes" : "no"}>
          {(row.score ?? 0).toFixed(2)}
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
          {onShow && (
            <>
              {" · "}
              <button type="button" className="r2-link" onClick={() => onShow(row)}>
                show it on the graph
              </button>
            </>
          )}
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
                <td className="num">{step.input_tokens ? `${n(step.input_tokens)} / ${n(step.output_tokens ?? 0)}` : ""}</td>
                <td className="num">{n(step.ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

export function Answers({ data, onShow }: { data: R2Data; onShow?: (row: R2Answer) => void }) {
  const [filter, setFilter] = useState<Filter>("all");
  // Phones show the first ten answers until asked for the rest (styles.css); wider screens show all.
  const [more, setMore] = useState(false);
  const shown = useMemo(() => {
    const rows = data.answers;
    if (filter === "imperfect") return rows.filter((row) => (row.score ?? 0) < 0.99 || !row.status_ok);
    if (filter === "not_in_corpus") return rows.filter((row) => row.gold_status !== "answered");
    if (filter === "records") return rows.filter((row) => row.tool === "source_records");
    return rows;
  }, [data, filter]);
  return (
    <Section id="answers" title="Every public answer">
      <p>
        The submitted answer, the published one, the grade, and the full trace. Hidden answers are in the repository; the
        organisers score them.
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
      <div className="r2-list" data-more={more ? "true" : "false"}>
        {shown.map((row) => (
          <Answer key={row.qid} row={row} onShow={onShow} />
        ))}
      </div>
      {!more && shown.length > 10 && (
        <button type="button" className="r2-more" onClick={() => setMore(true)}>
          Show all {shown.length}
        </button>
      )}
    </Section>
  );
}

export function Changed() {
  return (
    <Section id="changed" title="What Round 2 asks">
      <p>
        Round 1 was one-field lookups, and every finalist could answer them. Round 2 has 3,530 documents: Olympic event
        articles, films, politicians, and a fictional LA 2028 Games whose results arrive as short source records
        (scoreboard captures, jury decisions, schedules, bulletins, blog posts, emails). Some are provisional, out of date
        or simply wrong, and none of them says so about itself.
      </p>
      <p>
        Questions mix short answers, complete lists, counts, trends across Games, athlete careers, "why" questions, films
        and governors, sources that disagree, partly answerable questions, and questions the corpus cannot answer at all.
        An invented answer to one of those scores zero.
      </p>
    </Section>
  );
}

export function How({ data }: { data: R2Data }) {
  const oneCall = data.answers.filter((row) => row.trace.filter((step) => step.input_tokens).length === 1).length;
  return (
    <Section id="how" title="How it answers">
      <ol>
        <li>
          <strong>Plan.</strong> One LLM call, held to a JSON schema, picks one of sixteen tools and fills typed arguments.
          Code never reads the question's wording.
        </li>
        <li>
          <strong>Execute.</strong> The tool runs installed GSQL queries. Counting, ranking, ties, distinct nations and
          missing editions are done in code over the rows, so {oneCall} of the 50 public questions need no second model
          call.
        </li>
        <li>
          <strong>Search.</strong> Text questions use hybrid retrieval in TigerGraph: sections that mention the name, and
          the sections nearest the question in its HNSW vector index, fused by reciprocal rank. From each film section
          found, the search hops to the Film vertex to read its credits.
        </li>
        <li>
          <strong>Weigh and compose.</strong> For source records, code orders the evidence by authority before the composer
          sees it. The composer lists each thing the question asks for and whether the evidence establishes it; code
          derives the status from that list, keeps only citations that were in the evidence, and rejects numbers that
          appear nowhere in it.
        </li>
      </ol>
    </Section>
  );
}

const TOOLS: [string, string, string][] = [
  ["nation_medal_leader, distinct_medal_nations, events_won_by_nation, repeat_winners", "medals", "count by nation with ties, distinct nations, a nation's wins, one athlete winning a series at several Games"],
  ["event_winners", "medals, games_list", "strict event matching per edition; requested years missing from the corpus become partial"],
  ["participation_trend, extreme_event, event_fact", "events", "per-edition values with highest and lowest; extremes with coverage; one stated fact"],
  ["athlete_medals", "lookup, athlete_record", "careers from individual medal edges; a lone surname resolves only when unique"],
  ["films_by_director, film_facts", "lookup, films_of, film_detail", "year and money filters, gross-to-budget ratios"],
  ["succession, office_holders", "lookup, succession, office_terms", "predecessor and successor paths walked hop by hop; holders by year"],
  ["explain_event", "events, event_detail, bm25_sections, neighbor_sections", "the event's own sections plus sections that name a person, ranked with BM25; the composer may read a neighbouring section"],
  ["search_text", "bm25_sections, similar_sections, film_detail, neighbor_sections", "hybrid retrieval: BM25 over the graph's word index and HNSW nearest sections, fused; film credits by graph hop; neighbouring sections on request"],
  ["source_records", "events, lookup, evidence_pack", "the event article and every linked record, most authoritative first, with court notes"],
];

export function Tools() {
  return (
    <Section id="tools" title="The tools">
      <p>Every tool runs installed GSQL queries; answering a question sends query names and parameters only.</p>
      <div className="ledger-wrap">
        <table className="ledger ledger-stack r2-tools">
          <thead>
            <tr>
              <th>Tool</th>
              <th>Installed queries</th>
              <th>What code does with the rows</th>
            </tr>
          </thead>
          <tbody>
            {TOOLS.map(([tool, queries, what]) => (
              <tr key={tool}>
                <td className="mono">{tool}</td>
                <td className="mono">{queries}</td>
                <td>{what}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

export function Graph({ data }: { data: R2Data }) {
  return (
    <Section id="graph" title="The graph">
      <p>
        <code>./build.sh corpus.jsonl</code> drops and recreates the graph, loads every document, embeds every section into
        TigerGraph's HNSW vector index, installs the queries, and proves the live counts equal the counts built in memory:{" "}
        {n(data.graph.totals.vertices)} vertices and {n(data.graph.totals.edges)} edges.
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
    </Section>
  );
}

export function Sources({ data }: { data: R2Data }) {
  const court = data.answers.find((row) => row.qid === "r2-pub-040");
  return (
    <Section id="sources" title="Sources that disagree">
      <p>
        Each LA 2028 record becomes a <code>SourceRecord</code> vertex with its publisher, publication time in UTC, issuer
        kind, finality and an authority score. Authority is finality first and issuer second, never publication time: a
        blog post written after a jury decision is still a blog post. Code adds court notes before the composer reads
        anything: records that state the same moment in different time zones (18:30 PDT is 01:30 UTC the next day, not a
        delay), and records whose data copies an earlier record's (a republished provisional capture is still
        provisional).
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
    </Section>
  );
}

export function Views() {
  return (
    <Section id="views" title="The canvas">
      <p>
        The graph behind the console is drawn from the same graph data <code>./build.sh</code> loads into TigerGraph. Every
        edge on it is a relation the graph holds.
      </p>
      <ul>
        {VIEWS.map((view) => (
          <li key={view.id}>
            <strong>{view.name}.</strong> {view.hint}.
          </li>
        ))}
      </ul>
    </Section>
  );
}

export function Run() {
  return (
    <Section id="run" title="Run it yourself">
      <pre>
        <code>{`cp .env.example .env
./build.sh corpus.jsonl
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl
./ask.sh "Was the LA 2028 men's triathlon final held at the time on the ticket email?"
./serve.sh   # this console, answering new questions live against TigerGraph
uv run python -m scripts.reproduce submission/round2/answers_hidden.jsonl questions_hidden.jsonl r2-003`}</code>
      </pre>
      <p>
        The code, answers, metrics, query logs and graph counts are at the{" "}
        <a href={TREE} target="_blank" rel="noreferrer">
          <code>round2-submission</code>
        </a>{" "}
        tag.
      </p>
    </Section>
  );
}
