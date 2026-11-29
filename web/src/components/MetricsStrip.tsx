// The headline numbers on the first screen, read from the submitted Round 2 metrics.
import type { R2Data } from "../round2";
import { tokens } from "../format";

export function MetricsStrip({ data, onOpen }: { data: R2Data | null; onOpen: () => void }) {
  if (!data) return null;
  const pub = data.metrics.public;
  const hid = data.metrics.hidden;
  const cells: { label: string; value: string; unit?: string; color?: string }[] = [
    { label: "Public accuracy", value: `${pub.accuracy_pct}`, unit: "%", color: "var(--agentic)" },
    { label: "Dev · new questions", value: `${data.dev.accuracy_pct}`, unit: "%" },
    { label: "TigerGraph in every answer", value: `${pub.answers_with_tigergraph_step + hid.answers_with_tigergraph_step}`, unit: "/ 100" },
    { label: "Re-run status", value: (data.reproduced.status ?? "").split("/")[0] ?? "", unit: `/ ${(data.reproduced.status ?? "").split("/")[1] ?? ""}` },
    { label: "Tokens / q", value: tokens(pub.tokens_per_question_avg) },
    { label: "LLM calls / q", value: pub.llm_calls_per_question_avg.toFixed(2) },
    { label: "Latency p50", value: (pub.latency_ms_p50 / 1000).toFixed(1), unit: "s" },
  ];
  return (
    <button className="strip pointer-events-auto text-left" onClick={onOpen} title="Open the full results">
      {cells.map((cell) => (
        <div key={cell.label} className="strip-cell">
          <div className="strip-label" style={cell.color ? { color: cell.color } : undefined}>
            {cell.label}
          </div>
          <div className="strip-value">
            {cell.value}
            {cell.unit && <small>{cell.unit}</small>}
          </div>
        </div>
      ))}
    </button>
  );
}
