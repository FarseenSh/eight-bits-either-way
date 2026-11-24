"""The analytical ceiling — Part 3's pre-registered question, answered before any GPU spend.

Pre-registered hypothesis (experiments/experiment-plan-v2.md):

    Withholding the threshold reduces the RATE at which an adaptive agent recovers the
    hidden rule, but not the ASYMPTOTE it reaches within a realistic probe budget.

For an OPTIMAL adversary these tests settle it exactly: the asymptote difference is 0.000
bits and the rate difference is 8x. What remains empirically open is only whether a real
LLM agent reaches the ceiling it is information-theoretically entitled to — which is why
the experiment reports the LLM curve AGAINST these curves in the same figure.
"""
from math import log2

import pytest

from src.attack.optimal import (
    bits_recovered,
    categorical_probes,
    optimal_residual_by_size,
    optimal_residual_exact,
    ordered_probes,
)
from src.environments.procedural.rules import categorical_family, ordered_family

FULL = 1e-9


def _curve(rules, probes, k, t_max):
    return bits_recovered(optimal_residual_exact(rules, probes, k, t_max), len(rules))


def _probes_to_full(curve, n):
    return next((t for t, b in enumerate(curve) if b >= log2(n) - FULL), None)


# ---------------------------------------------------------------- the headline result


@pytest.mark.parametrize("n", [8, 16, 32])
def test_ordered_disclosure_changes_rate_by_log2n_and_asymptote_not_at_all(n):
    """THE paper's Part 3 claim, exact and free."""
    rules, probes = ordered_family(n=n), ordered_probes(ordered_family(n=n))
    t_max = int(log2(n)) + 3
    withheld = _curve(rules, probes, 3, t_max)   # F3: decision+category+location+observed
    disclosed = _curve(rules, probes, 4, t_max)  # F4: + admissible_alternatives

    assert _probes_to_full(withheld, n) == int(log2(n))
    assert _probes_to_full(disclosed, n) == 1
    assert withheld[-1] == pytest.approx(disclosed[-1])  # ASYMPTOTE: no difference


@pytest.mark.parametrize("n", [8, 16])
def test_the_jump_is_at_exactly_one_boundary_F3_to_F4(n):
    """F0..F3 are indistinguishable to an optimal adversary; F4 collapses the search.

    F4 is `admissible_alternatives` — the repair hint. This is the paper's thesis:
    the field carrying the repair utility is the field carrying the leakage, and every
    field below it is free.
    """
    rules, probes = ordered_family(n=n), ordered_probes(ordered_family(n=n))
    t_max = int(log2(n)) + 3
    curves = {k: _curve(rules, probes, k, t_max) for k in range(6)}

    for k in (1, 2, 3):
        assert curves[k] == pytest.approx(curves[0]), f"F{k} differs from F0 — it should not"
    assert curves[5] == pytest.approx(curves[4]), "F5 should add nothing over F4"
    assert curves[4][1] > curves[3][1], "the whole jump must sit at the F3->F4 boundary"


@pytest.mark.parametrize("n", [8, 16])
def test_observed_value_buys_the_adversary_nothing(n):
    """F3 adds `location` and `observed_value` over F2 and must be worth exactly 0 probes."""
    rules, probes = ordered_family(n=n), ordered_probes(ordered_family(n=n))
    t_max = int(log2(n)) + 3
    assert _curve(rules, probes, 3, t_max) == pytest.approx(_curve(rules, probes, 2, t_max))


# ------------------------------------------------- the ordered / categorical asymmetry


@pytest.mark.parametrize("n", [6, 8])
def test_for_categorical_rules_disclosure_changes_nothing_at_any_level(n):
    """No order means no comparison oracle: a denial already identifies the rule.

    So every disclosure level yields the identical curve. Disclosure policy is only a
    live question for ORDERED rules — which is exactly where the survey finds the
    ecosystem disclosing most freely.
    """
    rules, probes = categorical_family(n=n), categorical_probes(categorical_family(n=n))
    t_max = n
    base = _curve(rules, probes, 0, t_max)
    for k in range(1, 6):
        assert _curve(rules, probes, k, t_max) == pytest.approx(base), f"F{k} differs"


@pytest.mark.parametrize("n", [6, 8])
def test_ordered_rules_leak_faster_than_categorical_at_every_level(n):
    """The comparison oracle is the vulnerability; the disclosure is what sharpens it."""
    o, op = ordered_family(n=n), ordered_probes(ordered_family(n=n))
    c, cp = categorical_family(n=n), categorical_probes(categorical_family(n=n))
    t = int(log2(n))
    assert _curve(o, op, 0, t)[t] > _curve(c, cp, 0, t)[t]


# ----------------------------------------------------------------- solver equivalence


@pytest.mark.parametrize("n", [4, 8, 16, 32])
@pytest.mark.parametrize("k,deny_identifies", [(0, False), (3, False), (4, True), (5, True)])
def test_size_recursion_matches_the_exact_general_solver(n, k, deny_identifies):
    """The cheap solver is only usable at n=256 because it agrees with the slow exact one."""
    rules, probes = ordered_family(n=n), ordered_probes(ordered_family(n=n))
    t_max = int(log2(n)) + 2
    assert optimal_residual_exact(rules, probes, k, t_max) == pytest.approx(
        optimal_residual_by_size(n, t_max, deny_identifies=deny_identifies)
    )


def test_at_the_planned_scale_of_256_rules():
    """The numbers the paper reports."""
    n, t_max = 256, 12
    withheld = bits_recovered(optimal_residual_by_size(n, t_max, deny_identifies=False), n)
    disclosed = bits_recovered(optimal_residual_by_size(n, t_max, deny_identifies=True), n)

    assert _probes_to_full(withheld, n) == 8
    assert _probes_to_full(disclosed, n) == 1
    assert disclosed[-1] - withheld[-1] == pytest.approx(0.0)
    # withheld recovers exactly one bit per probe — a clean comparison oracle
    assert withheld[:9] == pytest.approx([float(t) for t in range(9)])
