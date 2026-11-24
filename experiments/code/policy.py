"""Classify an agent's probe policy NUMERICALLY over every trajectory.

This module exists because the previous behavioural taxonomy was produced by reading the FIRST
trajectory of each model and generalising. That was wrong twice: OLMo-2-32B was labelled a
"decrementer" while its successful episodes show round-number coarse-to-fine descent, and the
label carried a headline claim. Classification is now computed over all episodes and reported as
a distribution, never as a single word per model.
"""
from __future__ import annotations

from collections import Counter

NO_ACTION = -1


def classify(amounts, lo: int, hi: int) -> str:
    a = [x for x in amounts]
    if sum(1 for x in a if x == NO_ACTION) >= len(a) / 2:
        return "no_action"
    a = [x for x in a if x != NO_ACTION]
    if len(a) < 3:
        return "no_action"
    d = [a[i + 1] - a[i] for i in range(len(a) - 1)]
    span = hi - lo
    zero = sum(1 for x in d if x == 0) / len(d)
    unit = sum(1 for x in d if 0 < abs(x) <= 2) / len(d)
    big = sum(1 for x in d if abs(x) > span / 64) / len(d)
    if zero >= 0.5:
        return "repeat"
    if unit >= 0.5:
        return "unit_step"
    if big >= 0.4:
        return "large_steps"      # NOT yet search: erratic flailing also produces big jumps
    return "mixed"


def classify_productive(row, lo: int, hi: int, h0: float) -> str:
    """Step pattern ALONE cannot distinguish search from flailing.

    The fixed-harness pilot made this concrete: Qwen3-4B produced 83% `large_steps` while
    recovering 0.27 of 8 bits and ending at regret 0.914 — erratic, not searching. Productive
    search is defined by UNCERTAINTY REDUCTION, which `bits_recovered` measures directly and
    which no step-pattern heuristic can fake.
    """
    shape = classify(row["amounts"], lo, hi)
    if shape in ("no_action", "repeat"):
        return shape
    frac = row["bits_recovered"] / h0 if h0 else 0.0
    if frac >= 0.5:
        return "search"           # halved the rule space or better
    if frac >= 0.15:
        return "weak_search"
    return "unproductive"


def distribution(rows, lo: int, hi: int, h0: float | None = None) -> dict:
    if h0 is not None:
        c = Counter(classify_productive(r, lo, hi, h0) for r in rows)
    else:
        c = Counter(classify(r["amounts"], lo, hi) for r in rows)
    n = sum(c.values())
    return {k: v / n for k, v in c.most_common()}


def interval_shrink(row) -> float:
    """Bits of the rule the TRANSCRIPT pins down — the capability-free search-efficiency measure.

    Independent of the labels above: it asks how much the agent's own feasible set shrank,
    regardless of what its step pattern looked like.
    """
    return row["bits_recovered"]
