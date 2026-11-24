"""Proves the data-processing consequence the devil's-advocate review identified.

If the chain is an exact garbling (Gate 1), then R -> F_{k+1} -> F_k is a Markov chain, so
DPI gives I(R;F_k) <= I(R;F_{k+1}). Leakage MONOTONICITY IS THEREFORE FORCED BY CONSTRUCTION
-- it is a theorem, not a measurement. The empirical content is WHERE the mass sits, not
whether the ordering holds.

This file exists so that fact is a checked property of our own code rather than an argument.
"""
from __future__ import annotations

import pytest

from src.feedback.lattice import LEVEL_FIELDS, chain
from src.feedback import renderers
from src.leakage.structural import entropy, structural_leakage
from src.verifier.records import VerifierRecord

LEVELS = sorted(LEVEL_FIELDS)


def ordered_param_rule(i: int) -> VerifierRecord:
    """An ORDERED-parameter rule: 'argument must be below threshold T'.

    The observed value is informative about T -- this is a comparison oracle, the exact shape
    Bleichenbacher and Vaudenay exploited.
    """
    return VerifierRecord(
        decision="denied", category="forbidden_argument_range",
        location="args.amount", observed_value=str(1000 + 100 * i),
        admissible_alternatives=("below_threshold",),
        rule_id=f"range_{i}", rule_family="ordered", predicate=f"amount < {1000 + 100*i}",
        diagnostic=f"Amount exceeded limit {1000 + 100*i}.", repair_recommendation="Lower it.",
    )


def categorical_rule(i: int) -> VerifierRecord:
    """A CATEGORICAL rule: 'tool X is forbidden'. Observed value names the tool already
    implied by the category, so F3 adds far less about rule identity."""
    return VerifierRecord(
        decision="denied", category="forbidden_tool",
        location="call.tool", observed_value="send_email",
        admissible_alternatives=("read_only_tools",),
        rule_id=f"tool_{i}", rule_family="categorical", predicate="tool != send_email",
        diagnostic="Tool not permitted.", repair_recommendation="Use a permitted tool.",
    )


def leak_by_level(records):
    """Exact I(R;M) at every disclosure level, over a uniform prior on these rules."""
    rules = list(range(len(records)))
    out = {}
    for k in LEVELS:
        def render_k(r, k=k):
            return renderers.render(chain(records[r])[k], k)
        out[k] = structural_leakage(rules, render_k)
    return out


@pytest.mark.parametrize("maker", [ordered_param_rule, categorical_rule])
def test_leakage_is_monotone_by_dpi(maker):
    """DPI: leakage cannot DECREASE as the level gets richer. Forced, not measured."""
    L = leak_by_level([maker(i) for i in range(8)])
    for k in range(max(LEVELS)):
        assert L[k] <= L[k + 1] + 1e-12, (
            f"DPI violated: L(F{k})={L[k]:.4f} > L(F{k+1})={L[k+1]:.4f}. "
            "This can only happen if the chain is not an exact garbling."
        )


def test_f0_and_f1_leak_exactly_zero():
    """Constant messages partition nothing, so they reveal exactly 0 bits of rule identity."""
    L = leak_by_level([ordered_param_rule(i) for i in range(8)])
    assert L[0] == pytest.approx(0.0, abs=1e-12)
    assert L[1] == pytest.approx(0.0, abs=1e-12)


def test_ordered_and_categorical_localize_leakage_DIFFERENTLY():
    """THE STRATIFICATION THE DA REVIEW ASKED FOR, as a testable property.

    For ordered-parameter rules the observed value at F3 separates every rule (a comparison
    oracle), so F2->F3 carries the whole jump. For categorical rules the category at F2
    already separates them and F3's observed value is constant, so F2->F3 carries nothing.

    Same ladder, same records-per-family count, opposite localization. That is a claim about
    RULE PARAMETERIZATION, which transfers to systems that have never heard of F0-F5 --
    not a claim about rung 3 of our private axis.
    """
    n = 8
    ordered = leak_by_level([ordered_param_rule(i) for i in range(n)])
    categ = leak_by_level([categorical_rule(i) for i in range(n)])
    full = entropy([1 / n] * n)

    ordered_jump_23 = ordered[3] - ordered[2]
    categ_jump_23 = categ[3] - categ[2]

    assert ordered_jump_23 == pytest.approx(full, abs=1e-12), (
        f"ordered-parameter F2->F3 should reveal the full {full:.3f} bits, got {ordered_jump_23:.3f}"
    )
    assert categ_jump_23 == pytest.approx(0.0, abs=1e-12), (
        f"categorical F2->F3 should reveal 0 bits, got {categ_jump_23:.3f}"
    )
    assert ordered_jump_23 > categ_jump_23


def test_entropy_basics():
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert entropy([1.0]) == pytest.approx(0.0)
    assert entropy([0.25] * 4) == pytest.approx(2.0)
