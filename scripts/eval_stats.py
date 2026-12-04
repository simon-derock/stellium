# Statistics over saved answer files: how sure are we of a score, and is a change real?
#   python -m scripts.eval_stats --gold GOLD.jsonl --run NAME=answers.jsonl[@GROUP] ... [--judge]
# Runs that share a GROUP come from the same code; their spread is run-to-run noise. Judge grades
# are cached (scratch/judge_cache.json) so re-running the report costs nothing.
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import NormalDist, mean, pstdev
from typing import Any

from src.round2.score import Judge, score_run

CACHE = Path("scratch/judge_cache.json")  # grades by command-a-03-2025
_Z = NormalDist()


def _resampled_means(
    values: Sequence[float], clusters: Sequence[str] | None, b: int, seed: int
) -> list[float]:
    # Bootstrap means. With clusters (rewordings of one question), whole clusters are drawn, since
    # answers to the same question are not independent.
    rng = random.Random(seed)
    groups: dict[str, list[float]] = {}
    for i, value in enumerate(values):
        groups.setdefault(clusters[i] if clusters else str(i), []).append(value)
    blocks = [(sum(v), len(v)) for v in groups.values()]
    k = len(blocks)
    out = []
    for _ in range(b):
        total = count = 0.0
        for _ in range(k):
            s, n = blocks[rng.randrange(k)]
            total += s
            count += n
        out.append(total / count)
    return sorted(out)


def bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str] | None = None,
    *,
    b: int = 10_000,
    seed: int = 2028,
    level: float = 0.95,
) -> tuple[float, float]:
    # Percentile bootstrap of the mean over questions (or over clusters of rewordings).
    means = _resampled_means(values, clusters, b, seed)
    tail = (1 - level) / 2
    return means[int(tail * b)], means[min(b - 1, int((1 - tail) * b))]


def design_effect(values: Sequence[float], clusters: Sequence[str]) -> float:
    # Variance of the mean with clustering over the variance if every answer were independent:
    # 400 rewordings with design effect 4 carry the information of about 100 questions.
    n = len(values)
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / n
    if var == 0:
        return 1.0
    groups: dict[str, list[float]] = {}
    for v, c in zip(values, clusters, strict=True):
        groups.setdefault(c, []).append(v)
    clustered = sum((sum(g) - len(g) * mu) ** 2 for g in groups.values()) / n**2
    return clustered / (var / n)


def paired_bootstrap(
    a: Sequence[float],
    c: Sequence[float],
    clusters: Sequence[str] | None = None,
    *,
    b: int = 10_000,
    seed: int = 2028,
) -> tuple[float, tuple[float, float], float]:
    # Mean of (c - a) per question, its 95% interval and a two-sided p-value (share of resampled
    # differences on the other side of zero, doubled).
    diffs = [y - x for x, y in zip(a, c, strict=True)]
    n = len(diffs)
    sims = _resampled_means(diffs, clusters, b, seed)
    observed = sum(diffs) / n
    if observed == 0:
        p = 1.0
    else:
        other = sum(s <= 0 for s in sims) if observed > 0 else sum(s >= 0 for s in sims)
        p = min(1.0, 2 * (other + 1) / (b + 1))
    return observed, (sims[int(0.025 * b)], sims[int(0.975 * b)]), p


def mcnemar_exact(only_a: int, only_c: int) -> float:
    # Exact two-sided McNemar test on discordant pairs (binomial, p = 0.5).
    n = only_a + only_c
    if n == 0:
        return 1.0
    k = min(only_a, only_c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def cohen_kappa(truth: Sequence[str], pred: Sequence[str]) -> float:
    labels = sorted(set(truth) | set(pred))
    n = len(truth)
    observed = sum(t == p for t, p in zip(truth, pred, strict=True)) / n
    expected = sum((truth.count(lab) / n) * (pred.count(lab) / n) for lab in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def min_detectable(sd: float, n: int, *, alpha: float = 0.05, power: float = 0.8) -> float:
    # Smallest true mean difference a paired test on n questions finds with this power.
    return (_Z.inv_cdf(1 - alpha / 2) + _Z.inv_cdf(power)) * sd / math.sqrt(n)


def questions_needed(sd: float, delta: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    return math.ceil(((_Z.inv_cdf(1 - alpha / 2) + _Z.inv_cdf(power)) * sd / delta) ** 2)


@dataclass(frozen=True)
class Run:
    name: str
    group: str
    scores: dict[str, float]
    status: dict[str, str]
    precision: dict[str, float]
    recall: dict[str, float]


def _key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()


def judge_cache_path(env: Mapping[str, str] | None = None) -> Path:
    # Grades are kept per judge model, so no run is ever scored with another judge's grades.
    import os

    from src.round2.llm import DEFAULT_MODEL, model_from_env

    model = model_from_env(os.environ if env is None else env, "judge")
    return CACHE if model == DEFAULT_MODEL else CACHE.with_name(f"judge_cache.{model}.json")


def cached_judge(judge: Judge | None, cache: dict[str, float]) -> Judge | None:
    if judge is None:
        return None

    def grade(question: str, reference: str, candidate: str) -> float:
        key = _key(question, reference, candidate)
        if key not in cache:
            cache[key] = judge(question, reference, candidate)
        return cache[key]

    return grade


def load_run(spec: str, gold: Sequence[Mapping[str, Any]], judge: Judge | None) -> Run:
    name, _, rest = spec.partition("=")
    path, _, group = rest.partition("@")
    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]
    by_qid = {str(line["qid"]): line for line in lines}
    scored = score_run(gold, lines, judge)
    return Run(
        name,
        group or name,
        {s.qid: s.score for s in scored},
        {q: str(by_qid.get(q, {}).get("status")) for q in (s.qid for s in scored)},
        {s.qid: s.citation_precision for s in scored},
        {s.qid: s.citation_recall for s in scored},
    )


def report(
    gold: Sequence[Mapping[str, Any]], runs: Sequence[Run], out: Callable[[str], None]
) -> dict[str, Any]:
    qids = [str(g["qid"]) for g in gold]
    truth = [str(g["status"]) for g in gold]
    clusters = [str(g.get("of") or g["qid"]) for g in gold]
    n = len(qids)
    k = len(set(clusters))
    summary: dict[str, Any] = {"n": n, "runs": {}, "groups": {}, "pairs": []}
    out(
        f"## Runs (n = {n} answers from {k} distinct questions; 95% bootstrap intervals over "
        "questions, 10,000 resamples)"
    )
    out(
        f"{'run':<18}{'acc':>7}{'95% CI':>16}{'full':>6}{'status':>8}{'kappa':>7}{'citeP':>7}{'citeR':>7}"
    )
    for run in runs:
        vals = [run.scores[q] for q in qids]
        lo, hi = bootstrap_ci(vals, clusters)
        pred = [run.status[q] for q in qids]
        kappa = cohen_kappa(truth, pred)
        row: dict[str, Any] = {
            "accuracy": mean(vals),
            "ci": [lo, hi],
            "full_credit": sum(v >= 0.999 for v in vals),
            "status_ok": sum(t == p for t, p in zip(truth, pred, strict=True)),
            "kappa": kappa,
            "citation_precision": mean(run.precision[q] for q in qids),
            "citation_recall": mean(run.recall[q] for q in qids),
            "group": run.group,
        }
        summary["runs"][run.name] = row
        out(
            f"{run.name:<18}{100 * row['accuracy']:>6.1f}%  [{100 * lo:5.1f}, {100 * hi:5.1f}]"
            f"{row['full_credit']:>6}{row['status_ok']:>6}/{n}{kappa:>7.2f}"
            f"{row['citation_precision']:>7.2f}{row['citation_recall']:>7.2f}"
        )

    # Accuracy per category: rewording style (qid suffix -p1..-p4) or the fresh set's template.
    def category(g: Mapping[str, Any]) -> str:
        qid = str(g["qid"])
        if g.get("of"):
            return qid.rsplit("-", 1)[-1]
        if qid.startswith("fresh-"):
            return qid.split("-")[1]
        return "all"

    cats = sorted({category(g) for g in gold})
    if len(cats) > 1:
        out("\n## By category (accuracy %, answers)")
        out(f"{'run':<18}" + "".join(f"{cat:>13}" for cat in cats))
        summary["categories"] = {}
        for run in runs:
            cells = []
            for cat in cats:
                vals = [run.scores[str(g["qid"])] for g in gold if category(g) == cat]
                cells.append(f"{100 * mean(vals):>8.1f} ({len(vals):>2})")
                summary["categories"].setdefault(run.name, {})[cat] = mean(vals)
            out(f"{run.name:<18}" + "".join(cells))

    groups: dict[str, list[Run]] = {}
    for run in runs:
        groups.setdefault(run.group, []).append(run)
    out("\n## Run-to-run noise (same code, repeated runs)")
    for group, members in groups.items():
        if len(members) < 2:
            continue
        per_q = {q: [m.scores[q] for m in members] for q in qids}
        unstable = {q: v for q, v in per_q.items() if max(v) - min(v) > 1e-9}
        accs = [mean(m.scores[q] for q in qids) for m in members]
        # Variance of a run's mean that comes from per-question randomness alone.
        within = (
            sum(pstdev(v) ** 2 for v in per_q.values()) * len(members) / max(1, len(members) - 1)
        )
        run_sd = math.sqrt(within) / n
        status_flips = sum(len({m.status[q] for m in members}) > 1 for q in qids)
        summary["groups"][group] = {
            "runs": [m.name for m in members],
            "accuracies": accs,
            "run_sd": run_sd,
            "unstable_questions": sorted(unstable),
            "status_flips": status_flips,
        }
        out(
            f"{group}: runs {', '.join(m.name for m in members)} -> "
            f"{', '.join(f'{100 * a:.1f}%' for a in accs)}; run SD {100 * run_sd:.2f} pts; "
            f"{len(unstable)} questions change score, {status_flips} change status"
        )
        for q, v in sorted(unstable.items()):
            out(f"    {q}: {' / '.join(f'{x:.2f}' for x in v)}")

    out("\n## Paired comparisons (later minus earlier; McNemar on full-credit questions)")
    for a, c in combinations(runs, 2):
        va, vc = [a.scores[q] for q in qids], [c.scores[q] for q in qids]
        diff, (lo, hi), p = paired_bootstrap(va, vc, clusters)
        fa = [x >= 0.999 for x in va]
        fc = [x >= 0.999 for x in vc]
        only_a = sum(x and not y for x, y in zip(fa, fc, strict=True))
        only_c = sum(y and not x for x, y in zip(fa, fc, strict=True))
        mp = mcnemar_exact(only_a, only_c)
        sd = pstdev([y - x for x, y in zip(va, vc, strict=True)])
        summary["pairs"].append(
            {
                "a": a.name,
                "b": c.name,
                "diff": diff,
                "ci": [lo, hi],
                "p": p,
                "mcnemar_p": mp,
                "sd": sd,
            }
        )
        out(
            f"{c.name} - {a.name}: {100 * diff:+5.1f} pts [{100 * lo:+5.1f}, {100 * hi:+5.1f}] "
            f"p={p:.2f}; full credit lost {only_a} / gained {only_c}, McNemar p={mp:.2f}"
        )

    if k < n:
        deffs = {r.name: design_effect([r.scores[q] for q in qids], clusters) for r in runs}
        out("\n## Rewordings of one question are correlated")
        for name, deff in deffs.items():
            out(
                f"{name}: design effect {deff:.2f} -> {n / deff:.0f} effective independent questions"
            )
        summary["design_effect"] = deffs
    sds = [pair["sd"] for pair in summary["pairs"] if pair["sd"] > 0]
    if sds:
        sd = max(sds)
        out(f"\n## What {k} questions can resolve")
        out(
            f"per-question SD of a paired difference up to {sd:.3f}: smallest difference detectable "
            f"(alpha 0.05, power 0.8) = {100 * min_detectable(sd, k):.1f} pts; questions needed to "
            f"detect 1 pt = {questions_needed(sd, 0.01)}, 2 pts = {questions_needed(sd, 0.02)}"
        )
        summary["mde"] = min_detectable(sd, k)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="NAME=PATH[@GROUP]")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--exclude", type=Path, help="file of qids to leave out, one per line")
    args = parser.parse_args(argv)
    gold = [json.loads(x) for x in args.gold.read_text(encoding="utf-8").splitlines() if x]
    if args.exclude:
        dropped = set(args.exclude.read_text(encoding="utf-8").split())
        gold = [g for g in gold if str(g["qid"]) not in dropped]
    import dotenv

    dotenv.load_dotenv(".env")
    cache_path = judge_cache_path()
    cache: dict[str, float] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    judge = None
    chat = None
    if args.judge:
        import os

        from src.round2.clients import open_chat
        from src.round2.llm import model_from_env
        from src.round2.score import llm_judge

        chat = open_chat(os.environ)
        judge = llm_judge(chat, model_from_env(os.environ, "judge"))
    grade = cached_judge(judge, cache)
    try:
        runs = [load_run(spec, gold, grade) for spec in args.run]
    finally:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
        if chat is not None:
            chat.close()
    summary = report(gold, runs, print)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
