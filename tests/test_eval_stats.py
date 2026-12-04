# The statistics behind every accuracy claim: intervals, clustering, paired tests, power.
from __future__ import annotations

import random

from scripts.eval_stats import (
    bootstrap_ci,
    cohen_kappa,
    design_effect,
    mcnemar_exact,
    min_detectable,
    paired_bootstrap,
    questions_needed,
)

_RNG = random.Random(1)
_V = [float(_RNG.random() < 0.9) for _ in range(100)]


def test_four_copies_of_each_answer_carry_no_more_information_than_one() -> None:
    copies = [x for x in _V for _ in range(4)]
    clusters = [str(i) for i in range(100) for _ in range(4)]
    assert round(design_effect(_V, [str(i) for i in range(100)]), 2) == 1.0
    assert round(design_effect(copies, clusters), 2) == 4.0
    assert bootstrap_ci(copies, clusters) == bootstrap_ci(_V)
    lo, hi = bootstrap_ci(copies)
    assert hi - lo < bootstrap_ci(_V)[1] - bootstrap_ci(_V)[0]


def test_paired_difference_and_exact_mcnemar() -> None:
    base = [1.0] * 40 + [0.0] * 10
    better = [1.0] * 48 + [0.0] * 2
    diff, (lo, hi), p = paired_bootstrap(base, better)
    assert round(diff, 2) == 0.16 and lo > 0 and p < 0.01
    assert mcnemar_exact(0, 5) == 0.0625
    assert mcnemar_exact(0, 0) == 1.0
    assert paired_bootstrap(base, base)[2] == 1.0


def test_kappa_and_power() -> None:
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert cohen_kappa(list("aabb"), list("abab")) == 0.0
    assert round(min_detectable(0.144, 50), 3) == 0.057
    assert questions_needed(0.144, 0.01) == 1628
