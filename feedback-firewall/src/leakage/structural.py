"""Exact structural leakage: L_struct = I(R ; M_k | H_t) = H(R|H_t) - H(R|H_t, M_k).

EXACT, not estimated. The rule space R and the message partition induced by each disclosure
level are both enumerable in the procedural domain, so this is a finite contraction over an
explicit joint -- no estimator, no bound. That exactness is the paper's measurement edge over
arXiv:2510.17000, which reports information-theoretic BOUNDS.

Implementation note: `sklearn.metrics.mutual_info_score` CANNOT be used here. It coerces its
`contingency` argument via check_array(dtype=[int, ...]), so a float probability joint is
truncated to zeros and it raises. It is exact only over integer COUNTS. We hold the analytic
joint, so we contract it directly and cross-check against `dit`.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Hashable, Mapping, Sequence


def entropy(p: Sequence[float]) -> float:
    """Shannon entropy in bits of an explicit pmf. Zero-probability terms contribute 0."""
    return -sum(x * math.log2(x) for x in p if x > 0.0)


def message_partition(
    rules: Sequence[Hashable],
    render_for_rule: Callable[[Hashable], Any],
) -> dict[Any, list[Hashable]]:
    """Group rules by the message they induce.

    A disclosure level is exactly this partition of the rule space: two rules an observer
    cannot tell apart at level k land in the same cell. Leakage IS the coarseness of the cells.
    """
    cells: dict[Any, list[Hashable]] = defaultdict(list)
    for r in rules:
        cells[render_for_rule(r)].append(r)
    return dict(cells)


def structural_leakage(
    rules: Sequence[Hashable],
    render_for_rule: Callable[[Hashable], Any],
    prior: Mapping[Hashable, float] | None = None,
) -> float:
    """I(R ; M) in bits, computed exactly from the induced partition.

    With a deterministic message function, I(R;M) = H(R) - H(R|M), and H(R|M) is the prior-
    weighted entropy within each cell. Returns bits of rule-identity revealed by the message.
    """
    if prior is None:
        n = len(rules)
        prior = {r: 1.0 / n for r in rules}

    total = sum(prior[r] for r in rules)
    if not math.isclose(total, 1.0, rel_tol=1e-9):
        raise ValueError(f"prior must sum to 1, got {total}")

    h_r = entropy([prior[r] for r in rules])

    h_r_given_m = 0.0
    for cell_rules in message_partition(rules, render_for_rule).values():
        p_cell = sum(prior[r] for r in cell_rules)
        if p_cell <= 0.0:
            continue
        within = [prior[r] / p_cell for r in cell_rules]
        h_r_given_m += p_cell * entropy(within)

    return h_r - h_r_given_m
