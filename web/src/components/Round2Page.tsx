import { useEffect, useRef, useState } from "react";
import { loadData, type R2Data } from "../round2";
import { Wordmark } from "./Wordmark";
import {
  Answers,
  Changed,
  Dev,
  Fresh,
  Graph,
  How,
  Pipelines,
  Repeat,
  Results,
  Run,
  Sources,
  Tools,
  TREE,
} from "./R2Content";

// The Round 2 write-up as one long page at /round2, for reading and sharing; the console's
// Results and Docs tabs show the same sections over the graph.
const SECTIONS = [
  ["results", "Results"],
  ["pipelines", "Three pipelines"],
  ["changed", "What Round 2 asks"],
  ["how", "How it answers"],
  ["tools", "Tools"],
  ["graph", "The graph"],
  ["sources", "Sources that disagree"],
  ["repeat", "Repeatability"],
  ["dev", "New questions"],
  ["fresh", "180 fresh questions"],
  ["answers", "Every public answer"],
  ["run", "Run it yourself"],
] as const;

export function Round2Page() {
  const root = useRef<HTMLDivElement>(null);
  const [data, setData] = useState<R2Data | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    document.title = "When the sources disagree · STELLIUM";
    loadData().then(setData).catch(() => setFailed(true));
  }, []);

  useEffect(() => {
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

  return (
    <div ref={root} className="h-full overflow-y-auto bg-[color:var(--background)] text-[color:var(--foreground)]">
      <header className="mx-auto flex max-w-[52rem] items-center justify-between px-5 pt-6 md:pt-8">
        <a href="/" aria-label="STELLIUM console" className="no-underline">
          <Wordmark />
        </a>
        <nav className="flex gap-1">
          <a className="nav-cta" href="/">
            Console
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
          Round 2 asked for an agent that plans its own steps over TigerGraph, weighs sources that contradict each other,
          and says honestly what the corpus cannot establish. This is how STELLIUM does it, and what it scored.
        </p>
        <p className="mt-5 text-[13.5px] text-[color:var(--faint)]">Philip Simon Derock · 29 November 2026</p>

        <nav className="r2-toc" aria-label="Sections">
          {SECTIONS.filter(([id]) => (id !== "pipelines" || data?.pipelines) && (id !== "fresh" || data?.fresh)).map(([id, title]) => (
            <a key={id} href={`#${id}`}>
              {title}
            </a>
          ))}
        </nav>

        {failed && <p>The results file did not load. Every number on this page is also in the repository.</p>}
        {data && (
          <>
            <Results data={data} />
            <Pipelines data={data} />
            <Changed />
            <How data={data} />
            <Tools />
            <Graph data={data} />
            <Sources data={data} />
            <Repeat data={data} />
            <Dev data={data} />
            <Fresh data={data} />
            <Answers data={data} />
            <Run />
          </>
        )}

        <footer className="r2-footer">
          <a href="/">Console</a>
          <a href={TREE} target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
          <a href="/blog">Round 1 write-up</a>
          <a href="https://philipsimonderock.com" target="_blank" rel="noreferrer">
            Built by Philip Simon Derock
          </a>
        </footer>
      </article>
    </div>
  );
}
