// Copies the committed benchmark documents into the site before every build, so the Benchmark page
// and the metrics strip load from the site itself and never wait on the API or the graph.
import { copyFileSync, mkdirSync, readdirSync, writeFileSync } from "node:fs";

const from = new URL("../../docs/metrics/", import.meta.url);
const to = new URL("../public/metrics/", import.meta.url);

mkdirSync(to, { recursive: true });
const names = readdirSync(from)
  .filter((file) => file.endsWith(".json"))
  .map((file) => file.slice(0, -".json".length))
  .sort();
for (const name of names) copyFileSync(new URL(`${name}.json`, from), new URL(`${name}.json`, to));
writeFileSync(new URL("index.json", to), JSON.stringify(names));
console.log(`published ${names.length} benchmark documents: ${names.join(", ")}`);
