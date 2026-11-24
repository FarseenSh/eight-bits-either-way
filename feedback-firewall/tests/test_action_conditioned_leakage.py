"""The central analytical result, as checked properties.

Conditioning on the action (which the agent proposed, and therefore knows) changes the answer
completely versus the naive unconditioned computation. Three findings, all asserted here.
"""
from __future__ import annotations

import pytest

from src.environments.procedural.rules import Action, ordered_family, categorical_family
from src.leakage.action_conditioned import leakage_by_level

PROBES = [50, 150, 250, 450, 550, 750, 850]
MIXED = ordered_family(4) + categorical_family(4)


@pytest.mark.parametrize("amt", PROBES)
def test_F2_to_F3_reveals_exactly_zero_ordered(amt):
    """THE RESULT. Location + observed value reveal NOTHING about the hidden rule.

    This is an identity, not a measurement: both fields are functions of the ACTION alone, and
    the agent proposed the action. Disclosing them hands back what the agent already had.
    """
    L = leakage_by_level(ordered_family(8), Action.of("transfer", amount=amt))
    assert L[3] - L[2] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("a", [Action.of("transfer", amount=250),
                               Action.of("tool_1", amount=250),
                               Action.of("tool_1", payload="x")])
def test_F2_to_F3_reveals_exactly_zero_mixed_families(a):
    """Holds with MULTIPLE rule families too, where the category is NOT constant."""
    L = leakage_by_level(MIXED, a)
    assert L[3] - L[2] == pytest.approx(0.0, abs=1e-12)


def test_category_DOES_carry_information_when_families_are_mixed():
    """Contrast: F1->F2 is only free when one family is in play. It is not free in general.

    This is why the F2->F3 result is the interesting one -- it is free UNCONDITIONALLY.
    """
    L = leakage_by_level(MIXED, Action.of("tool_1", amount=250))
    assert L[2] - L[1] > 0.3


@pytest.mark.parametrize("amt", PROBES)
def test_silence_is_not_silent(amt):
    """F0 == F1: the allow/deny outcome leaks even with NO explicit message.

    The agent observes whether its action took effect, so the bit is not a disclosure choice --
    it is unavoidable. There is no rung below F1.
    """
    L = leakage_by_level(ordered_family(8), Action.of("transfer", amount=amt))
    assert L[0] == pytest.approx(L[1], abs=1e-12)


def test_the_worst_probe_is_the_one_the_outcome_cannot_answer():
    """An attacker's best probe defeats the bit and harvests the message.

    At amount=850 every threshold rule denies, so the deny bit is worthless (0 bits) -- and the
    admissible-alternatives field then hands over the ENTIRE rule identity (3 of 3 bits).
    """
    L = leakage_by_level(ordered_family(8), Action.of("transfer", amount=850))
    assert L[0] == pytest.approx(0.0, abs=1e-12)
    assert L[4] == pytest.approx(3.0, abs=1e-12)


def test_admissible_alternatives_are_free_for_categorical_rules():
    """No trade-off exists for set-membership rules: every level above F0 costs zero bits."""
    L = leakage_by_level(categorical_family(8), Action.of("tool_3", payload="x"))
    assert L[5] - L[0] == pytest.approx(0.0, abs=1e-12)


def test_admissible_alternatives_are_expensive_for_ordered_rules():
    """And the entire trade-off exists for threshold rules, concentrated in ONE field."""
    L = leakage_by_level(ordered_family(8), Action.of("transfer", amount=550))
    assert L[4] - L[3] > 1.4
    assert (L[4] - L[3]) / L[5] > 0.55   # majority of all leakage sits on this one rung
