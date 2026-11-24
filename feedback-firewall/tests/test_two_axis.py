"""The two-axis claim: V is free, T is the entire cost."""
from __future__ import annotations

import pytest

from src.environments.procedural.rules import Action, ordered_family, categorical_family
from src.feedback.two_axis import leakage_grid

PROBES = [150, 250, 450, 550, 750, 850]


@pytest.mark.parametrize("amt", PROBES)
def test_V_axis_is_free_ordered(amt):
    """Echoing the observed value costs EXACTLY zero bits, at both settings of T."""
    g = leakage_grid(ordered_family(8), Action.of("transfer", amount=amt))
    assert g["value-only"] == pytest.approx(g["constant"], abs=1e-12)
    assert g["both"] == pytest.approx(g["threshold-only"], abs=1e-12)


@pytest.mark.parametrize("amt", PROBES)
def test_T_axis_carries_the_entire_cost_ordered(amt):
    """Disclosing the threshold is where every additional bit comes from."""
    g = leakage_grid(ordered_family(8), Action.of("transfer", amount=amt))
    assert g["threshold-only"] >= g["constant"] - 1e-12


def test_T_axis_is_also_free_for_categorical_rules():
    """No trade-off exists for set-membership rules: BOTH axes are free."""
    g = leakage_grid(categorical_family(8), Action.of("tool_3", payload="x"))
    assert len(set(round(v, 12) for v in g.values())) == 1


def test_the_grid_collapses_to_two_values_not_four():
    """THE RESULT. Four disclosure idioms, but only TWO distinct leakage levels --
    because one of the two axes the field varies is informationally inert."""
    g = leakage_grid(ordered_family(8), Action.of("transfer", amount=550))
    assert len({round(v, 12) for v in g.values()}) == 2
    assert g["constant"] == pytest.approx(g["value-only"], abs=1e-12)
    assert g["threshold-only"] == pytest.approx(g["both"], abs=1e-12)
    assert g["threshold-only"] > g["constant"]
