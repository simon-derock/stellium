// The console's Results and Docs tabs: the Round 2 write-up in sections, over the dimmed graph.
import type { R2Answer, R2Data } from "../round2";
import { LongPage } from "./LongPage";
import {
  Answers,
  Changed,
  Dev,
  DOCS_SECTIONS,
  Fresh,
  Graph,
  How,
  Pipelines,
  Repeat,
  Results,
  resultsSections,
  Run,
  Sources,
  Tools,
  Views,
} from "./R2Content";

export function ResultsTab({ data, onShow }: { data: R2Data | null; onShow: (row: R2Answer) => void }) {
  return (
    <LongPage sections={resultsSections(data)}>
      <h1>Results</h1>
      <p className="lede">
        STELLIUM's submitted Round 2 runs, how well they reproduce, how it does on questions it has never seen, and every
        public answer with its full trace.
      </p>
      {data ? (
        <>
          <Results data={data} />
          <Pipelines data={data} />
          <Repeat data={data} />
          <Dev data={data} />
          <Fresh data={data} />
          <Answers data={data} onShow={onShow} />
        </>
      ) : (
        <p>Loading the results…</p>
      )}
    </LongPage>
  );
}

export function DocsTab({ data }: { data: R2Data | null }) {
  return (
    <LongPage sections={DOCS_SECTIONS}>
      <h1>How STELLIUM works</h1>
      <p className="lede">
        An agent that plans one tool call over TigerGraph, lets the graph and code do the counting, weighs sources that
        disagree, and says what the corpus cannot establish. <a href="/round2">Read it as one page</a>.
      </p>
      <Changed />
      {data && <How data={data} />}
      <Tools />
      {data && <Graph data={data} />}
      {data && <Sources data={data} />}
      <Views />
      <Run />
    </LongPage>
  );
}
