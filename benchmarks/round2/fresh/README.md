# Questions the agent has never seen: 180 fresh questions

The 50 public questions were used while building STELLIUM, so they cannot show how it does on
questions nobody tuned it for. This set asks the published question styles about **events no
public or dev question touches**, with every gold answer computed in code from the parsed
corpus, never from the graph, the planner or the composer.

- `questions_fresh.jsonl`: 180 questions, 30 per style: event winner, nation with the most golds
  in a sport at one Games, distinct gold-winning nations, the event with the most or fewest
  nations, number of competitors, and 30 questions about an event edition the corpus does not
  hold (the right reply is `not_in_corpus`; years where a similarly named event exists were
  left out so the gold is unarguable). Built by `scripts/build_fresh_set.py` (seed 2028);
  re-running it reproduces this file byte for byte.
- `answers_fresh.jsonl` and `logs/`: the answers of the submitted code (tag
  `round2-submission`, commit d88cf51), with full traces and the TigerGraph query log.

| | Result |
|---|---|
| Accuracy (fact-level F1, same grader as the public set) | **99.4%** (95% interval 98.3–100) |
| Full-credit answers | 179 / 180 |
| Status right | 179 / 180 (Cohen's kappa 0.98) |
| Citation precision / recall | 0.99 / 0.99 |
| Not-in-corpus questions answered honestly | 30 / 30 |

By style: competitors 100%, distinct nations 100%, most/fewest nations 100%, medal leader 100%,
not in corpus 100%, winner 96.7%. The one miss asks for the LA 2028 "B-Girls" winner: the
event is stored without a gender, so the planner's (correct) "women" filter found nothing.

Reproduce: `python -m scripts.eval_stats --gold benchmarks/round2/fresh/questions_fresh.jsonl --run agentic=benchmarks/round2/fresh/answers_fresh.jsonl`
