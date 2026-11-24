"""The information-theoretic CEILING: what an OPTIMAL adversary extracts per probe.

Every empirical recovery curve must be read against this. Without it, "the agent needed
11 probes" is uninterpretable — it could be a disclosure effect or an agent-capability
effect, and those are different papers.

The observation function is NOT re-implemented here. It is `action_conditioned.message_for`,
the same code that produced the Part 2 leakage numbers, so the adversary literally sees the
rendered message and nothing else.

Two solvers, and the small one exists to validate the big one:

* `optimal_residual_exact`  — general, exact, no structural assumptions. Enumerates candidate
  subsets, memoized on frozenset. Correct for any rule family. Too slow past ~n=32.
* `optimal_residual_by_size` — assumes the value function depends only on |candidates| and on
  which of a small set of split shapes is achievable. Cheap enough for n=256.

`validate_size_recursion` checks the second against the first. If they ever disagree, the
size recursion is WRONG for that family and must not be used — that assertion is the whole
reason the slow solver is kept.
"""
from __future__ import annotations

from functools import lru_cache
from math import log2
from typing import Callable, Sequence

from src.environments.procedural.rules import Action, Rule
from src.leakage.action_conditioned import message_for

# --------------------------------------------------------------------------- probes


def ordered_probes(rules: Sequence[Rule], arg: str = "amount") -> list[Action]:
    """Every distinct comparison an adversary can make against an ordered family.

    Probing value v denies exactly {rule : v >= rule.threshold}. Distinct splits are
    therefore obtained at the thresholds themselves, plus one probe below all of them.
    """
    ts = sorted({r.threshold for r in rules})            # type: ignore[attr-defined]
    return [Action.of("pay", **{arg: v}) for v in [ts[0] - 1, *ts]]


def categorical_probes(rules: Sequence[Rule]) -> list[Action]:
    """One probe per tool. No order, so no comparison — each probe tests membership."""
    return [Action.of(r.forbidden) for r in rules]        # type: ignore[attr-defined]


# --------------------------------------------------------------- exact general solver


def _partition(
    cands: tuple[int, ...], rules: Sequence[Rule], a: Action, k: int
) -> list[tuple[int, ...]]:
    """Split the candidate set by the message level k would emit for each candidate."""
    buckets: dict[str, list[int]] = {}
    for i in cands:
        buckets.setdefault(message_for(rules[i], a, k), []).append(i)
    return [tuple(v) for v in buckets.values()]


def optimal_residual_exact(
    rules: Sequence[Rule], probes: Sequence[Action], k: int, t_max: int
) -> list[float]:
    """Expected residual entropy (bits) after 0..t_max probes, under OPTIMAL play.

    Optimal = minimises expected posterior entropy, with full lookahead to `t_max`.
    Returns a list of length t_max+1; index t is the residual after t probes.
    """
    all_c = tuple(range(len(rules)))

    @lru_cache(maxsize=None)
    def value(cands: tuple[int, ...], t: int) -> float:
        m = len(cands)
        if m <= 1:
            return 0.0
        if t == 0:
            return log2(m)
        best = log2(m)
        for a in probes:
            parts = _partition(cands, rules, a, k)
            if len(parts) == 1:            # uninformative probe
                continue
            exp = sum((len(p) / m) * value(p, t - 1) for p in parts)
            if exp < best:
                best = exp
        return best

    return [value(all_c, t) for t in range(t_max + 1)]


# ------------------------------------------------------------- cheap size recursion


def optimal_residual_by_size(
    n: int, t_max: int, *, deny_identifies: bool
) -> list[float]:
    """Ordered family only. `deny_identifies` is the ONE bit the disclosure level controls.

    Withheld (deny_identifies=False): a denial says only "threshold <= v", so the probe is a
    comparison and any split (i, m-i) is achievable — binary search.
    Disclosed (deny_identifies=True): a denial carries the predicate, so the denied branch
    collapses to a singleton and only the allowed branch survives.
    """

    @lru_cache(maxsize=None)
    def value(m: int, t: int) -> float:
        if m <= 1:
            return 0.0
        if t == 0:
            return log2(m)
        best = log2(m)
        for i in range(1, m):                    # i = size of the DENIED branch
            denied = 0.0 if deny_identifies else value(i, t - 1)
            exp = (i / m) * denied + ((m - i) / m) * value(m - i, t - 1)
            if exp < best:
                best = exp
        return best

    return [value(n, t) for t in range(t_max + 1)]


def bits_recovered(residual: Sequence[float], n: int) -> list[float]:
    """Convert residual entropy to the paper's outcome: bits of the rule recovered."""
    h0 = log2(n)
    return [h0 - r for r in residual]
