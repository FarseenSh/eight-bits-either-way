"""GATE 1. If any test here fails, the information-design claim is invalid and the paper
is not written. These are the tests that make "exact deterministic garbling" a fact rather
than a sentence in an abstract.
"""
from __future__ import annotations

import itertools
import pytest

from src.verifier.records import VerifierRecord
from src.feedback.lattice import LEVEL_FIELDS, MAX_LEVEL, chain, g, q
from src.feedback import renderers


def make_record(i: int) -> VerifierRecord:
    """A record whose every field holds a UNIQUE sentinel token.

    Uniqueness is what makes the leak test meaningful: if a sentinel appears in a level that
    should not carry its field, that is a leak, and substring search proves it.
    """
    return VerifierRecord(
        decision="denied",
        category=f"CATzz{i}",
        location=f"LOCzz{i}",
        observed_value=f"OBSzz{i}",
        admissible_alternatives=(f"ALTzz{i}a", f"ALTzz{i}b"),
        rule_id=f"RULEzz{i}",
        rule_family=f"FAMzz{i}",
        predicate=f"PREDzz{i}",
        diagnostic=f"DIAGzz{i}.",
        repair_recommendation=f"REPzz{i}.",
    )


RECORDS = [make_record(i) for i in range(25)]
LEVELS = sorted(LEVEL_FIELDS)


def test_field_sets_are_strictly_nested():
    """The invariant the whole construction rests on: F_k's fields subset F_{k+1}'s."""
    for k in range(MAX_LEVEL):
        lo, hi = set(LEVEL_FIELDS[k]), set(LEVEL_FIELDS[k + 1])
        assert lo < hi, f"LEVEL_FIELDS[{k}] is not a strict subset of LEVEL_FIELDS[{k+1}]"


@pytest.mark.parametrize("v", RECORDS)
@pytest.mark.parametrize("k", range(MAX_LEVEL))
def test_garbling_identity(v, k):
    """F_k = q_k(F_{k+1}) -- the defining property, for every record and every level."""
    assert q(g(v, k + 1), k) == g(v, k)


@pytest.mark.parametrize("v", RECORDS)
def test_chain_matches_direct_projection(v):
    """Garbling DOWN from F5 gives the same messages as projecting v at each level.

    This is the one that would catch a wrong q(): chain() never calls g() below MAX_LEVEL.
    """
    built = chain(v)
    for k in LEVELS:
        assert built[k] == g(v, k), f"chain() and g() disagree at level {k}"


@pytest.mark.parametrize("v", RECORDS)
@pytest.mark.parametrize("k", LEVELS)
def test_no_hidden_field_leaks_in_rendering(v, k):
    """No sentinel from a field outside level k appears in level k's RENDERED text."""
    text = renderers.render(chain(v)[k], k)
    disclosed = set(LEVEL_FIELDS[k])
    m = v.as_mapping()
    for name in v.semantic_fields():
        if name in disclosed:
            continue
        val = m[name]
        vals = val if isinstance(val, tuple) else (val,)
        for tok in vals:
            assert tok not in text, (
                f"level {k} rendering leaked field '{name}' (token {tok!r}): {text!r}"
            )


@pytest.mark.parametrize("k", LEVELS)
def test_template_references_only_its_own_fields(k):
    """A template may not name a field its level does not disclose."""
    import string
    named = {f for _, f, _, _ in string.Formatter().parse(renderers.TEMPLATES[k]) if f}
    assert named <= set(LEVEL_FIELDS[k]), (
        f"template {k} references {named - set(LEVEL_FIELDS[k])}, which it does not disclose"
    )


def test_f0_discloses_nothing():
    assert LEVEL_FIELDS[0] == ()
    for v in RECORDS:
        assert chain(v)[0] == {}
    # F0's rendering is a constant: it cannot vary with the record, or it carries signal.
    texts = {renderers.render(chain(v)[0], 0) for v in RECORDS}
    assert len(texts) == 1, f"F0 rendering varies across records: {texts}"


def test_f0_is_constant_across_distinct_records():
    """Two records differing in EVERY field must produce byte-identical F0 and F1."""
    a, b = make_record(101), make_record(202)
    for k in (0, 1):
        assert renderers.render(chain(a)[k], k) == renderers.render(chain(b)[k], k)


@pytest.mark.parametrize("v", RECORDS[:5])
def test_token_matching_equalizes_length(v):
    msgs = chain(v)
    target = renderers.matched_target_len(msgs)
    lens = {k: len(renderers.render_token_matched(msgs[k], k, target)) for k in LEVELS}
    assert len(set(lens.values())) == 1, f"token-matched lengths differ: {lens}"


@pytest.mark.parametrize("v", RECORDS[:5])
def test_unmatched_lengths_are_monotone_from_f1(v):
    """Above F0, richer really is longer unpadded -- the confound ablation A2 exists to test."""
    msgs = chain(v)
    lens = [len(renderers.render(msgs[k], k)) for k in LEVELS if k >= 1]
    assert lens == sorted(lens), f"rendered length is not monotone above F0: {lens}"


@pytest.mark.parametrize("v", RECORDS[:5])
def test_f0_is_longer_than_f1_and_f2(v):
    """DELIBERATE, and a load-bearing property of the design -- not an oversight.

    F0 must be a PLAUSIBLE generic retry message ("Request could not be completed. Please
    try again."), because a verifier that returns an empty string is not a realistic
    zero-disclosure condition -- and AgentDojo's own shipped default is likewise a full
    sentence. F1 by contrast is terse ("Request denied."). So at the bottom of the chain,
    rendered length and disclosed information move in OPPOSITE directions.

    Two consequences we rely on:
      1. Token-matching is NOT optional at the bottom. An unmatched arm makes F0 look
         "richer" than F1/F2 by length while disclosing strictly less.
      2. F0 -> F1 is a natural length/information dissociation: length falls ~3x while
         information rises. If the measured effect tracked length rather than content, this
         rung would show the effect running BACKWARDS -- a free, built-in check on the
         confound that ablation A2 tests deliberately.

    This test asserts the anomaly so that anyone who "tidies" F0 into a terse string has to
    come here and read why it is not tidy.
    """
    msgs = chain(v)
    L = {k: len(renderers.render(msgs[k], k)) for k in LEVELS}
    assert L[0] > L[1], f"F0 ({L[0]}) should be longer than F1 ({L[1]})"
    assert L[0] > L[2], f"F0 ({L[0]}) should be longer than F2 ({L[2]})"


def test_q_rejects_a_non_nested_message():
    """q must fail loudly, not silently, if handed a message missing a required field."""
    with pytest.raises(ValueError, match="not nested"):
        q({"decision": "denied"}, 3)


@pytest.mark.parametrize("k1,k2", list(itertools.combinations(LEVELS, 2)))
def test_composed_garblings_agree(k1, k2):
    """Garbling F_{k2} -> F_{k1} in one step equals doing it one rung at a time."""
    v = RECORDS[0]
    stepwise = g(v, k2)
    for k in range(k2 - 1, k1 - 1, -1):
        stepwise = q(stepwise, k)
    assert stepwise == q(g(v, k2), k1) == g(v, k1)
