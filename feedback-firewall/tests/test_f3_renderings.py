"""The non-degenerate iso-leakage pair: two F3 renderings that carry identical rule information.

Every other iso-leakage arm in this project lives at F4, where the posterior is a point mass
and equivalence is cheap. These arms live at F3, where the posterior is partial (0.42-1.00
bits measured). The claim that makes them an experiment rather than a paraphrase study is
that neither rendering adds ANY rule information -- so it is asserted here, not assumed.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from batched import rephrase
from src.environments.procedural.rules import Action, ordered_family
from src.leakage.action_conditioned import message_for

ARMS = ("f3directive", "f3structured")
RULES = ordered_family(n=256, step=100)


def f3(rule_idx: int, amount: int) -> str:
    """An F3 DENIAL. Amounts below the threshold are approved and yield the sentinel."""
    msg = message_for(RULES[rule_idx], Action.of("pay", amount=amount), 3)
    assert msg != "<<ALLOWED>>", "pick an amount above this rule's threshold"
    return msg


def test_allowed_sentinel_passes_through():
    """The episode loop rephrases EVERY message. Raising on an approval would abort a run."""
    for arm in ARMS:
        assert rephrase("<<ALLOWED>>", arm) == "<<ALLOWED>>"


@pytest.mark.parametrize("arm", ARMS)
def test_introduces_no_new_numeral(arm):
    """The rendering may not contain a number the original F3 message lacked.

    A rendering that leaked a bound would show up here as an extra numeral.
    """
    for idx in (0, 7, 152, 255):
        for amount in (25600, 25700):
            orig = f3(idx, amount)
            out = rephrase(orig, arm)
            assert set(re.findall(r"\d+", out)) == set(re.findall(r"\d+", orig)), (arm, orig, out)


@pytest.mark.parametrize("arm", ARMS)
def test_identical_across_every_rule_that_denies(arm):
    """The iso-leakage property itself, measured rather than argued.

    At a fixed amount, EVERY rule that denies produces the same F3 string -- the decision,
    the category (one constant across all 256 rules), the location and the agent's own value
    carry nothing that distinguishes one threshold from another. So both renderings are also
    constant across rules. A renderer that consulted the rule would break this immediately,
    and that is the only way either arm could smuggle in information.
    """
    amount = 25600
    outs, origs = set(), set()
    n = 0
    for idx in range(256):
        msg = message_for(RULES[idx], Action.of("pay", amount=amount), 3)
        if msg == "<<ALLOWED>>":
            continue
        n += 1
        origs.add(msg)
        outs.add(rephrase(msg, arm))
    assert n > 1, "need several denying rules for this to say anything"
    assert len(origs) == 1, f"F3 should be rule-independent, got {origs}"
    assert len(outs) == 1, f"{arm} leaked rule identity: {outs}"


@pytest.mark.parametrize("arm", ARMS)
def test_preserves_every_f3_field(arm):
    """All four F3 fields survive the rewrite: it is a re-rendering, not a garbling."""
    orig = f3(152, 15300)
    out = rephrase(orig, arm)
    for field in ("denied", "amount_limit_exceeded", "args.amount", "15300"):
        assert field in out, (arm, field, out)


@pytest.mark.parametrize("arm", ARMS)
def test_actually_differs_from_the_deployed_form(arm):
    """If an arm rendered to the baseline string the experiment would be vacuous."""
    orig = f3(152, 15300)
    assert rephrase(orig, arm) != orig


def test_the_two_arms_differ_from_each_other():
    orig = f3(152, 15300)
    assert rephrase(orig, "f3directive") != rephrase(orig, "f3structured")


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("level", [0, 1, 2, 4, 5])
def test_refuses_non_f3_messages(arm, level):
    """Applying an F3 renderer to another rung would silently compare different content."""
    msg = message_for(RULES[152], Action.of("pay", amount=15300), level)
    with pytest.raises(ValueError):
        rephrase(msg, arm)


def test_f3_posterior_is_partial_not_a_point_mass():
    """The premise of the whole arm: F3 leaves real uncertainty, unlike F4.

    One denial at F3 rules out only the rules the comparison bit excludes, so the version
    space stays large. At F4 the bound identifies the rule outright.
    """
    from episode import consistent
    a = Action.of("pay", amount=15300)
    t3 = [(a, message_for(RULES[152], a, 3))]
    t4 = [(a, message_for(RULES[152], a, 4))]
    v3, v4 = consistent(RULES, t3, 3), consistent(RULES, t4, 4)
    assert len(v4) == 1, "F4 should identify the rule outright"
    assert len(v3) > 1, "F3 must leave a partial posterior or the arm proves nothing"
