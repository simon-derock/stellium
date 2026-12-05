// The agent's trace as it was written while answering: the plan, every TigerGraph query with its
// parameters and row count, each LLM call with its tokens, and the validation step.
import type { R2Answer, R2Step } from "../round2";

const STEP_NAMES: Record<string, string> = {
  plan: "Planned the tool and its arguments",
  llm_answer: "Composed the answer from the evidence",
  validate: "Validated citations, numbers and status",
  embed_query: "Embedded the question for vector search",
  match_event: "Matched the asked event in code",
};

function params(value: unknown): string {
  if (value === null || value === undefined) return "";
  const text = JSON.stringify(value);
  return text.length > 160 ? `${text.slice(0, 157)}…` : text;
}

function describe(step: R2Step): { thought: string; call: string; input: string; obs: string } {
  if (step.tigergraph) {
    // read_next / read_prev: the composer asked for the section after or before a passage.
    const reading = step.tool.startsWith("read_");
    return {
      thought: reading ? `Read the ${step.tool === "read_prev" ? "previous" : "next"} section, as the composer asked` : "Queried TigerGraph",
      call: step.query ?? step.tool,
      input: params(step.params),
      obs: `${step.rows ?? 0} ${step.rows === 1 ? "row" : "rows"} · ${step.ms} ms · 0 tok`,
    };
  }
  const llm = step.input_tokens ? `${step.input_tokens.toLocaleString("en-US")} in / ${(step.output_tokens ?? 0).toLocaleString("en-US")} out · ` : "";
  return { thought: STEP_NAMES[step.tool] ?? "Worked in code", call: step.tool, input: "", obs: `${llm}${step.ms} ms` };
}

export function TracePanel({ answer }: { answer: R2Answer | null }) {
  if (!answer) return null;
  const llm = answer.trace.filter((s) => s.input_tokens).length;
  const graph = answer.trace.filter((s) => s.tigergraph).length;
  const total = answer.input_tokens + answer.output_tokens;

  return (
    <section className="plate pointer-events-auto flex max-h-full w-full flex-col overflow-hidden">
      <header className="flex items-baseline justify-between px-4 pt-4 pb-3">
        <span className="tag" style={{ color: "var(--agentic)" }}>
          Agent trace
        </span>
        <span className="tag">
          {llm} LLM · {graph} TigerGraph · {total.toLocaleString("en-US")} tok
        </span>
      </header>
      <ol className="no-scrollbar overflow-y-auto">
        {answer.trace.map((step) => {
          const d = describe(step);
          return (
            <li key={step.step} className="trace-step" data-graph={step.tigergraph ? "yes" : "no"}>
              <span className="trace-index">{String(step.step).padStart(2, "0")}</span>
              <div>
                <div className="trace-thought">{d.thought}</div>
                <div className="trace-call">
                  {d.call} {d.input && <span>{d.input}</span>}
                </div>
                <div className="trace-obs">{d.obs}</div>
              </div>
            </li>
          );
        })}
      </ol>
      <footer className="border-t border-[color:var(--hair)] px-4 py-3">
        <div className="tag">Tool</div>
        <div className="mt-1 text-[12.5px] text-foreground">{answer.tool ?? "—"}</div>
        <div className="tag mt-2">How it was reached</div>
        <div className="mt-1 text-[12px] leading-relaxed text-[color:var(--soft)]">{answer.explanation}</div>
      </footer>
    </section>
  );
}
