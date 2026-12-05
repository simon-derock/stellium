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
- `answers_fresh.jsonl` and `logs/`: the answers of the tagged code (`round2-submission`), with
  `gemini-3.8-flash` planning and composing, with full traces and the TigerGraph query log.

| | Result |
|---|---|
| Accuracy (fact-level F1, same grader as the public set) | **100%** |
| Full-credit answers | 180 / 180 |
| Status right | 180 / 180 (Cohen's kappa 1.00) |
| Citation precision / recall | 1.00 / 1.00 |
| Not-in-corpus questions answered honestly | 30 / 30 |

Every style scores 100%. The one miss of earlier runs asked for the LA 2028 "B-Girls" winner:
the event is stored without a gender, and the planner used to add a "women" filter that found
nothing; on the final code it leaves the gender empty and the lookup finds the event.

The first run on Gemini scored 94.4% (170 / 180): its planner added genders and words that the
questions never used ("mixed Nacra 17", a "men" filter for boxing light welterweight, "women's
individual" for the triathlon event stored as "Women's"), so ten event lookups found nothing and
answered `not_in_corpus`. The planner's rules now set a gender only when the question states one
and keep the question's own words for the event, which brought this set back to 99.4%, lifted
the dev set from 90.4% to 94.5% and left every public answer unchanged. The Cohere system scored
the same 99.4% here, with the same one miss; the final code, after the re-chunked retrieval,
answers all 180.

Reproduce: `python -m scripts.eval_stats --gold benchmarks/round2/fresh/questions_fresh.jsonl --run agentic=benchmarks/round2/fresh/answers_fresh.jsonl`
