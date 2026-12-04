// Round 2 data for the console. The canvas is projected in the browser from catalog.json (built
// by scripts/export_round2_site.py from the same graph data ./build.sh loads into TigerGraph), so
// it needs no server. Answers are the recorded runs with their real traces; when the console is
// served next to a running TigerGraph (./serve.sh), new questions are answered live.
import type { GraphEdge, GraphNode, LayerId, Snapshot, ViewId } from "./graph/graph";

export interface R2Step {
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

export interface R2Answer {
  qid: string;
  question: string;
  status: "answered" | "partial" | "not_in_corpus";
  answer: unknown;
  explanation: string;
  citations: string[];
  tool: string | null;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  trace: R2Step[];
  // Graded public answers carry the published answer and the grade.
  gold_status?: string;
  gold_answer?: unknown;
  score?: number;
  status_ok?: boolean;
  // Where the line came from: a recorded run, or the live agent.
  origin?: "public" | "dev" | "live";
}

export interface R2Metrics {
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

export interface R2Pipeline {
  pipeline: string;
  accuracy_pct: number;
  accuracy_ci95: [number, number];
  full_credit: number;
  status_correct: number;
  invented_answers: number;
  citation_precision: number;
  citation_recall: number;
  tokens_per_question_avg: number;
  latency_ms_avg: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
  llm_calls_per_question_avg: number;
  tigergraph_queries_per_question_avg: number;
  cost_usd_total: number;
}

// The three-pipeline comparison (benchmarks/round2/pipelines/summary.json).
export interface R2Pipelines {
  questions: number;
  llm: string;
  vector_db: string;
  pipelines: R2Pipeline[];
  paired_comparisons: {
    comparison: string;
    accuracy_gain_pts: number;
    ci95: [number, number];
    p_bootstrap: number;
    mcnemar_p: number;
  }[];
}

// Fresh questions with gold computed from the corpus, answered by the submitted code.
export interface R2Fresh {
  questions: number;
  accuracy_pct: number;
  full_credit: number;
  status_ok: number;
  styles: Record<string, number>;
}

export interface R2Data {
  models?: { llm: string; embeddings: string; judge: string | null };
  pipelines?: R2Pipelines;
  fresh?: R2Fresh;
  metrics: { public: R2Metrics; hidden: R2Metrics };
  graded_accuracy_pct: number;
  dev: R2Metrics;
  rerun: R2Metrics;
  reproduced: Record<string, string>;
  graph: { vertices: Record<string, number>; edges: Record<string, number>; totals: { vertices: number; edges: number } };
  answers: R2Answer[];
  dev_answers: R2Answer[];
}

// [id, label, year, season, sport, venue, synthetic]
type EventRow = [string, string, number, string, string, string, number];
// [id, title, year, directors]
type FilmRow = [string, string, number, string[]];
// [doc_id, name, [office, start, end, predecessor, successor][]]
type PersonRow = [string, string, [string, number, number, string, string][]];
// [id, title, source, published, finality, authority, about event ids]
type RecordRow = [string, string, string, string, string, number, string[]];

export interface Catalog {
  events: EventRow[];
  films: FilmRow[];
  people: PersonRow[];
  records: RecordRow[];
}

const once = <T,>(load: () => Promise<T>) => {
  let pending: Promise<T> | null = null;
  return () => (pending ??= load().catch((exc) => ((pending = null), Promise.reject(exc))));
};

async function json<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return (await response.json()) as T;
}

export const loadData = once(() =>
  json<R2Data>("/round2/data.json").then((data) => {
    data.answers.forEach((a) => (a.origin = "public"));
    data.dev_answers.forEach((a) => (a.origin = "dev"));
    return data;
  }),
);
const loadRaw = once(() => json<Catalog>("/round2/catalog.json"));

/* ------------------------------------------------------------------ *
 * Catalog index and the canvas projection (ported from the Round 1 API's graph_view.py)
 * ------------------------------------------------------------------ */

interface Event {
  id: string;
  label: string;
  year: number;
  season: string;
  sport: string;
  venue: string;
  synthetic: boolean;
}

export interface Index {
  events: Event[];
  byEvent: Map<string, Event>;
  films: Map<string, FilmRow>;
  people: Map<string, PersonRow>;
  records: Map<string, RecordRow>;
  chains: Map<string, Event[]>;
}

const compact = (text: string) => text.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "");
const editionKey = (e: Event) => `${compact(e.sport)}|${e.season}|${compact(e.label)}`;
const gamesId = (e: Event) => `games:${e.year}-${e.season.toLowerCase()}`;
const weight = (count: number) => Math.round((1 + 2.2 * Math.log1p(count)) * 100) / 100;

export const loadIndex = once(async (): Promise<Index> => {
  const raw = await loadRaw();
  const events = raw.events.map(([id, label, year, season, sport, venue, synthetic]) => ({
    id,
    label,
    year,
    season,
    sport,
    venue,
    synthetic: synthetic === 1,
  }));
  const chains = new Map<string, Event[]>();
  for (const e of events) {
    if (!e.year || !e.label) continue;
    const key = editionKey(e);
    chains.set(key, [...(chains.get(key) ?? []), e]);
  }
  for (const chain of chains.values()) chain.sort((a, b) => a.year - b.year);
  return {
    events,
    byEvent: new Map(events.map((e) => [e.id, e])),
    films: new Map(raw.films.map((row) => [row[0], row])),
    people: new Map(raw.people.map((row) => [row[0], row])),
    records: new Map(raw.records.map((row) => [row[0], row])),
    chains,
  };
});

class Builder {
  nodes = new Map<string, GraphNode>();
  edges = new Map<string, GraphEdge>();

  node(id: string, type: string, layer: LayerId, label: string, count = 1, confidence = 1): string {
    if (!this.nodes.has(id)) {
      this.nodes.set(id, {
        id,
        type,
        layer,
        label,
        weight: weight(count),
        source_count: count,
        confidence,
        privacy_state: "public",
        scope: "corpus",
      });
    }
    return id;
  }
  games(e: Event, count = 1) {
    return this.node(gamesId(e), "Games", "games", `${e.year} ${e.season}`, count);
  }
  sport(sport: string, count = 1) {
    return this.node(`sport:${compact(sport)}`, "Sport", "sport", sport, count);
  }
  venue(venue: string, count = 1) {
    return this.node(`venue:${compact(venue)}`, "Venue", "venue", venue, count);
  }
  event(e: Event, layer: LayerId = "event", label?: string) {
    return this.node(e.id, "Event", layer, label ?? e.label);
  }
  edge(source: string, target: string, relationship: string, provenance: string) {
    const id = `${source}|${relationship}|${target}`;
    if (source !== target && !this.edges.has(id)) {
      this.edges.set(id, { id, source, target, relationship_type: relationship, confidence: 1, provenance_label: provenance });
    }
  }
  snapshot(disclosure: string): Snapshot {
    return { graph_nodes: [...this.nodes.values()], graph_edges: [...this.edges.values()], disclosure, source: "graph" };
  }
}

const count = <T,>(items: T[], key: (item: T) => string | null) => {
  const out = new Map<string, number>();
  for (const item of items) {
    const k = key(item);
    if (k) out.set(k, (out.get(k) ?? 0) + 1);
  }
  return out;
};

function constellation(ix: Index): Snapshot {
  const build = new Builder();
  const perGames = count(ix.events, (e) => (e.year ? gamesId(e) : null));
  const perSport = count(ix.events, (e) => e.sport || null);
  const pairs = count(ix.events, (e) => (e.year && e.sport ? `${gamesId(e)}|${e.sport}` : null));
  for (const e of ix.events) {
    if (!e.year || !e.sport) continue;
    const games = build.games(e, perGames.get(gamesId(e)));
    const sport = build.sport(e.sport, perSport.get(e.sport));
    build.edge(games, sport, "HELD_SPORT", `${pairs.get(`${games}|${e.sport}`)} events, Event.sport`);
  }
  return build.snapshot(`${perGames.size} Games and ${perSport.size} sports across ${ix.events.length} events.`);
}

function venues(ix: Index): Snapshot {
  const build = new Builder();
  const perVenue = count(ix.events, (e) => e.venue || null);
  const perGames = count(ix.events, (e) => (e.year ? gamesId(e) : null));
  for (const e of ix.events) {
    if (!e.venue || !e.year) continue;
    build.edge(build.venue(e.venue, perVenue.get(e.venue)), build.games(e, perGames.get(gamesId(e))), "HOSTED", "Event HELD_AT Venue");
  }
  return build.snapshot(`${perVenue.size} venues linked to the Games they hosted.`);
}

const LINEAGE_LIMIT = 400;

function lineage(ix: Index): Snapshot {
  const busiest = [...count(ix.events, (e) => e.sport || null)].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "";
  const build = new Builder();
  let shown = 0;
  for (const chain of ix.chains.values()) {
    if (chain[0]?.sport !== busiest || chain.length < 2) continue;
    for (let i = 1; i < chain.length && shown < LINEAGE_LIMIT; i++, shown++) {
      const earlier = chain[i - 1]!;
      const later = chain[i]!;
      for (const e of [earlier, later]) {
        build.event(e, "event", `${e.label} ${e.year}`);
        build.edge(e.id, build.games(e), "AT_GAMES", "Event.year, Event.season");
      }
      build.edge(later.id, earlier.id, "PRECEDES", "previous edition");
    }
  }
  return build.snapshot(`${busiest}: each event linked to its previous edition.`);
}

// LA 2028 source records, their publishers, and the events they report on: where the sources
// that disagree meet. Authority sets the record's confidence on the canvas.
function sources(ix: Index): Snapshot {
  const build = new Builder();
  for (const [id, title, source, published, finality, authority, about] of ix.records.values()) {
    build.node(id, "SourceRecord", "evidence", `${title} · ${published}`, 1, Math.min(1, authority / 100));
    if (source) build.edge(id, build.node(`source:${compact(source)}`, "Source", "answer", source), "PUBLISHED_BY", finality);
    for (const eventId of about) {
      const e = ix.byEvent.get(eventId);
      if (!e) continue;
      build.edge(id, build.event(e, "event", e.label), "ABOUT", `${finality}, authority ${authority}`);
      build.edge(e.id, build.games(e), "AT_GAMES", "Event.year, Event.season");
      build.edge(e.id, build.sport(e.sport), "IN_SPORT", "Event.sport");
    }
  }
  return build.snapshot(`${ix.records.size} LA 2028 source records, who published them and the events they report on.`);
}

const RIVALS = 12;

// The neighbourhood an answer cited: events with their Games, sport, venue, editions and rivals;
// films with their directors; officeholders with whom they followed and preceded; and source
// records with their publisher and the events they are about.
function investigation(ix: Index, focus: string[]): Snapshot {
  const build = new Builder();
  const ids = [...new Set(focus)];
  const cited = ids.filter((id) => ix.byEvent.has(id) || ix.films.has(id) || ix.people.has(id) || ix.records.has(id));
  for (const id of cited) {
    const e = ix.byEvent.get(id);
    if (e) build.event(e, "evidence", `${e.label} · ${e.year}`);
  }
  const addEvent = (e: Event, layer: LayerId) => {
    build.event(e, layer, layer === "evidence" ? `${e.label} · ${e.year}` : undefined);
    build.edge(e.id, build.games(e), "AT_GAMES", "Event.year, Event.season");
    build.edge(e.id, build.sport(e.sport), "IN_SPORT", "Event.sport");
    if (e.venue) build.edge(e.id, build.venue(e.venue), "HELD_AT", "Event HELD_AT Venue");
  };
  for (const id of cited) {
    const e = ix.byEvent.get(id);
    if (e) {
      addEvent(e, "evidence");
      const chain = ix.chains.get(editionKey(e)) ?? [];
      const at = chain.findIndex((other) => other.id === e.id);
      for (const n of [chain[at - 1], chain[at + 1]]) {
        if (at < 0 || !n) continue;
        build.event(n, "event", `${n.label} ${n.year}`);
        const [older, newer] = n.year < e.year ? [n, e] : [e, n];
        build.edge(newer.id, older.id, "PRECEDES", "previous edition");
      }
      const rivals = ix.events.filter((r) => r.sport === e.sport && r.year === e.year && r.season === e.season && r.id !== e.id);
      for (const r of rivals.slice(0, RIVALS)) {
        build.event(r);
        build.edge(r.id, build.games(r), "AT_GAMES", "Event.year, Event.season");
      }
      continue;
    }
    const film = ix.films.get(id);
    if (film) {
      const [, title, year, directors] = film;
      build.node(id, "Film", "evidence", year ? `${title} · ${year}` : title);
      for (const name of directors) {
        build.edge(build.node(`person:${compact(name)}`, "Person", "answer", name), id, "DIRECTED", "Film infobox");
      }
      continue;
    }
    const person = ix.people.get(id);
    if (person) {
      const [, name, terms] = person;
      build.node(id, "Person", "evidence", name);
      for (const [office, start, , predecessor, successor] of terms) {
        const term = build.node(`term:${id}:${compact(office)}:${start}`, "OfficeTerm", "games", start > 0 ? `${office} · ${start}` : office);
        build.edge(id, term, "HELD", "officeholder infobox");
        for (const [other, relation] of [[predecessor, "PRECEDED_BY"], [successor, "SUCCEEDED_BY"]] as const) {
          if (!other) continue;
          build.edge(term, build.node(`person:${compact(other)}`, "Person", "answer", other), relation, office);
        }
      }
      continue;
    }
    const record = ix.records.get(id);
    if (record) {
      const [, title, source, published, finality, authority, about] = record;
      build.node(id, "SourceRecord", "evidence", `${title} · ${published}`, 1, Math.min(1, authority / 100));
      if (source) build.edge(id, build.node(`source:${compact(source)}`, "Source", "answer", source), "PUBLISHED_BY", finality);
      for (const eventId of about) {
        const e = ix.byEvent.get(eventId);
        if (!e) continue;
        addEvent(e, cited.includes(eventId) ? "evidence" : "event");
        build.edge(id, e.id, "ABOUT", `${finality}, authority ${authority}`);
      }
    }
  }
  return build.snapshot(
    cited.length
      ? `${cited.length} cited ${cited.length === 1 ? "document" : "documents"} with their Games, editions, rivals, people and sources.`
      : "No cited documents: ask a question to see the part of the graph its answer used.",
  );
}

export async function snapshot(view: ViewId, focus: string[] = []): Promise<Snapshot> {
  const ix = await loadIndex();
  if (view === "venues") return venues(ix);
  if (view === "lineage") return lineage(ix);
  if (view === "sources") return sources(ix);
  if (view === "investigation") return investigation(ix, focus);
  return constellation(ix);
}

/** Cited documents the canvas can draw. */
export async function drawable(citations: string[]): Promise<string[]> {
  const ix = await loadIndex();
  return citations.filter((id) => ix.byEvent.has(id) || ix.films.has(id) || ix.people.has(id) || ix.records.has(id));
}

/* ------------------------------------------------------------------ *
 * Asking: the live agent when one is served next to TigerGraph, else the recorded runs
 * ------------------------------------------------------------------ */

const LIVE_URL = "/api/r2/ask";
const fold = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

// Only a console served from this machine (./serve.sh or npm run dev) can have a live agent; the
// hosted site never probes, so it never wakes another backend.
const LOCAL = ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);

export const liveAvailable = once(async () => {
  if (!LOCAL) return false;
  try {
    const response = await fetch("/api/r2/health", { signal: AbortSignal.timeout(2500) });
    return response.ok && (response.headers.get("content-type") ?? "").includes("json");
  } catch {
    return false;
  }
});

export class NotRecorded extends Error {}

export async function ask(question: string): Promise<R2Answer> {
  if (await liveAvailable()) {
    const response = await fetch(LIVE_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) throw new Error(`The live agent answered HTTP ${response.status}.`);
    return { ...((await response.json()) as R2Answer), question, origin: "live" };
  }
  const data = await loadData();
  const wanted = fold(question);
  const hit = [...data.answers, ...data.dev_answers].find((a) => fold(a.question) === wanted);
  if (!hit) throw new NotRecorded(question);
  return hit;
}
