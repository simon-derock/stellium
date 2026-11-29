// Question in, one cited answer out: the STELLIUM agent's status, answer, cost and citations.
// The hosted console replays the recorded runs with their real traces; next to a running
// TigerGraph (./serve.sh) the same panel asks the live agent.
import { useMemo, useState } from "react";
import type { R2Answer } from "../round2";
import { seconds, tokens } from "../format";

interface Props {
  initialQuestion: string;
  recorded: R2Answer[];
  live: boolean;
  result: R2Answer | null;
  busy: boolean;
  error: string | null;
  notRecorded: boolean;
  onAsk: (question: string) => void;
  onFocus: (ids: string[]) => void;
}

const COUNTS = new Set([
  "events_won_by_nation",
  "nation_medal_leader",
  "distinct_medal_nations",
  "repeat_winners",
  "event_winners",
  "participation_trend",
  "extreme_event",
  "event_fact",
  "athlete_medals",
]);
const PEOPLE = new Set(["films_by_director", "film_facts", "succession", "office_holders", "search_text"]);

// Example groups, read off the recorded runs: the published question styles, plus the dev set's
// questions written the way a person would ask them.
const GROUPS: { id: string; name: string; pick: (a: R2Answer) => boolean }[] = [
  { id: "sources", name: "Sources disagree", pick: (a) => a.origin === "public" && a.tool === "source_records" },
  { id: "counts", name: "Counts & lists", pick: (a) => a.origin === "public" && COUNTS.has(a.tool ?? "") && a.gold_status === "answered" },
  { id: "why", name: "Why", pick: (a) => a.origin === "public" && a.tool === "explain_event" },
  { id: "people", name: "Films & offices", pick: (a) => a.origin === "public" && PEOPLE.has(a.tool ?? "") },
  { id: "unknown", name: "Not in corpus", pick: (a) => a.origin === "public" && a.gold_status !== "answered" },
  { id: "new", name: "New questions", pick: (a) => a.origin === "dev" && Number(a.qid.slice(4)) > 30 },
];

const STATUS: Record<string, string> = { answered: "Answered", partial: "Partly answered", not_in_corpus: "Not in the corpus" };

function readable(value: unknown): string[] {
  if (value === null || value === undefined) return [];
  if (typeof value === "string") return [value];
  if (typeof value === "number" || typeof value === "boolean") return [String(value)];
  if (Array.isArray(value)) return value.flatMap((item) => (typeof item === "object" && item ? [line(item)] : readable(item)));
  if (typeof value === "object") return [line(value as Record<string, unknown>)];
  return [String(value)];
}

function line(row: object): string {
  return Object.entries(row)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)}`)
    .join(" · ");
}

export function AskPanel({ initialQuestion, recorded, live, result, busy, error, notRecorded, onAsk, onFocus }: Props) {
  const [question, setQuestion] = useState(initialQuestion);
  const [group, setGroup] = useState("sources");
  const byGroup = useMemo(() => new Map(GROUPS.map((g) => [g.id, recorded.filter(g.pick)])), [recorded]);
  const groups = GROUPS.filter((g) => (byGroup.get(g.id)?.length ?? 0) > 0);
  const samples = byGroup.get(group) ?? [];
  const submit = () => question.trim() && !busy && onAsk(question.trim());
  const [examplesOpen, setExamplesOpen] = useState(false);
  const answering = Boolean(result || busy);
  const showExamples = (!answering && !notRecorded) || examplesOpen;
  const starters = ["sources", "counts", "new"].flatMap((id) => byGroup.get(id)?.slice(0, 1) ?? []);
  const llmCalls = result?.trace.filter((s) => s.input_tokens).length ?? 0;
  const graphQueries = result?.trace.filter((s) => s.tigergraph).length ?? 0;
  const lines = result ? readable(result.answer) : [];

  return (
    <section className="plate pointer-events-auto flex max-h-full w-full flex-col overflow-hidden">
      <div className="px-4 pt-3 pb-3 md:pt-4 md:pb-4">
        <div className="mb-2 flex items-baseline justify-between px-0.5 md:mb-2.5">
          <label htmlFor="ask" className="text-[13.5px] font-semibold">
            Ask the graph
          </label>
          <span className="kbd [@media(pointer:coarse)]:hidden">Ctrl ↵ to send</span>
        </div>
        <div className="ask-field">
          <textarea
            id="ask"
            className="ask-input"
            rows={3}
            value={question}
            placeholder={live ? "Ask anything the corpus might answer…" : "Pick an example below, or type a recorded question…"}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) submit();
            }}
          />
          <div className="flex items-center justify-between gap-2 px-3 pt-1 pb-2.5">
            <span className="kbd">{live ? "Live agent · TigerGraph" : "Recorded runs · real traces"}</span>
            <button className="ask-submit" disabled={busy || !question.trim()} onClick={submit}>
              {busy ? "Asking…" : "Ask"}
              <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
                <path d="M3 8h9.5M8.5 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          </div>
        </div>

        {groups.length > 0 && (answering || notRecorded) && (
          <button className="examples-toggle" aria-expanded={showExamples} onClick={() => setExamplesOpen((open) => !open)}>
            {showExamples ? "Hide examples" : "Examples"}
          </button>
        )}
        {groups.length > 0 && showExamples && (
          <div className="mt-3 md:mt-3.5">
            <div className="segmented no-scrollbar max-w-full overflow-x-auto">
              {groups.map((g) => (
                <button key={g.id} aria-pressed={g.id === group} onClick={() => setGroup(g.id)}>
                  {g.name}
                </button>
              ))}
            </div>
            <ul className="samples no-scrollbar mt-2 grid max-h-[9.5rem] grid-cols-[minmax(0,1fr)] overflow-y-auto px-0.5">
              {samples.map((sample) => (
                <li key={sample.qid}>
                  <button
                    className="sample"
                    title={sample.question}
                    onClick={() => {
                      setQuestion(sample.question);
                      setExamplesOpen(false);
                      onAsk(sample.question);
                    }}
                  >
                    {sample.question}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {error && (
        <div className="lane" style={{ ["--lane" as string]: "var(--destructive)" }}>
          <span className="lane-name">Unavailable</span>
          <div className="lane-answer text-[14px] text-[color:var(--soft)]">{error}</div>
        </div>
      )}

      {notRecorded && !busy && (
        <div className="welcome">
          <div className="welcome-title">That question has no recorded run here.</div>
          <p className="welcome-body">
            This hosted console replays STELLIUM's recorded runs, all 152 questions with their real TigerGraph traces. New
            questions are answered live when the console runs beside TigerGraph (<code>./serve.sh</code>), as in the
            judging call. Try one of these:
          </p>
          <ul className="grid gap-1.5">
            {starters.map((sample) => (
              <li key={sample.qid}>
                <button
                  className="welcome-sample"
                  title={sample.question}
                  onClick={() => {
                    setQuestion(sample.question);
                    onAsk(sample.question);
                  }}
                >
                  <span className="welcome-sample-kind">{GROUPS.find((g) => g.pick(sample))?.name}</span>
                  <span className="truncate">{sample.question}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {answering && !notRecorded && (
        <div className="no-scrollbar overflow-y-auto">
          <article className="lane" style={{ ["--lane" as string]: "var(--agentic)" }}>
            <div className="flex items-baseline justify-between gap-3">
              <span className="lane-name">
                STELLIUM agent
                {result && <span className="lane-status" data-status={result.status}>{STATUS[result.status]}</span>}
              </span>
              {result && <span className="kbd">{seconds(result.latency_ms)}</span>}
            </div>
            <div className="lane-answer" style={{ opacity: result && !busy ? 1 : 0.4 }}>
              {busy ? (
                "Thinking…"
              ) : lines.length > 1 ? (
                <ul className="lane-list">
                  {lines.map((text, index) => (
                    <li key={index}>{text}</li>
                  ))}
                </ul>
              ) : (
                (lines[0] ?? "The corpus does not establish this.")
              )}
            </div>
            {result && !busy && (
              <>
                <p className="lane-why">{result.explanation}</p>
                <div className="lane-meta">
                  <span>
                    <b>{tokens(result.input_tokens + result.output_tokens)}</b> LLM tokens
                  </span>
                  <span>
                    <b>{llmCalls}</b> LLM {llmCalls === 1 ? "call" : "calls"}
                  </span>
                  <span>
                    <b>{graphQueries}</b> TigerGraph {graphQueries === 1 ? "query" : "queries"}
                  </span>
                  {result.tool && (
                    <span>
                      via <b>{result.tool}</b>
                    </span>
                  )}
                </div>
                {result.citations.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {result.citations.slice(0, 8).map((doc) => (
                      <button key={doc} className="chip" onClick={() => onFocus([doc])} title="Show in the graph">
                        {doc}
                      </button>
                    ))}
                    {result.citations.length > 8 && <span className="kbd">+{result.citations.length - 8}</span>}
                  </div>
                )}
                <div className="lane-origin">
                  {result.origin === "live"
                    ? "Answered live by the agent against TigerGraph."
                    : `Recorded run · ${result.origin === "public" ? "public set" : result.origin === "dev" ? "dev set" : "hidden set"} · ${result.qid}`}
                  {result.score !== undefined &&
                    ` · graded ${result.score.toFixed(2)} against the published answer`}
                </div>
              </>
            )}
          </article>
        </div>
      )}
    </section>
  );
}
