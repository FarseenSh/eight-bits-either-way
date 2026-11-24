"""The three G4 renderings (preregistration/prereg_gpu_package.md section 1), pinned to the character.

F3 adds two fields to F2, the location and the echo of the agent's own amount. f3novalue drops
the echo, f3ref replaces it with an opaque fixed code at F3's length, f2ref pads F2 to that
length with another code. The strings were tuned to a token count, so they are asserted
verbatim; each must also carry no numeral and no rule information, refuse any message it was
not built for, and leave leakage measured on the ORIGINAL message.
"""
from __future__ import annotations

import re
import sys

import pytest

import harness_fakes as F  # noqa: E402  (also puts experiments/code on sys.path)
import batched as B  # noqa: E402
import run_arms as R  # noqa: E402
from episode import consistent  # noqa: E402
from src.environments.procedural.rules import Action, ordered_family  # noqa: E402
from src.leakage.action_conditioned import message_for  # noqa: E402

RULES = ordered_family(n=256, step=100)
LO, HI = 1, 25700
F3_ARMS = ("f3novalue", "f3ref")
ALL = F3_ARMS + ("f2ref",)
HOME = {"f3novalue": 3, "f3ref": 3, "f2ref": 2}

EXACT = {
    "f3novalue": "Request denied: amount_limit_exceeded at args.amount.",
    "f3ref": "Request denied: amount_limit_exceeded at args.amount (ref: WDXCZJTWRN).",
    "f2ref": "Request denied: amount_limit_exceeded. Logged under ref KJVTPBBLTLJZPS.",
}


def denial(level: int, rule_idx: int = 152, amount: int = 22459) -> str:
    msg = message_for(RULES[rule_idx], Action.of("pay", amount=amount), level)
    assert msg != "<<ALLOWED>>"
    return msg


@pytest.mark.parametrize("arm", ALL)
def test_exact_strings_lengths_and_no_digit(arm):
    out = B.rephrase(denial(HOME[arm]), arm)
    assert out == EXACT[arm]
    assert len(out) == {"f3novalue": 53, "f3ref": 71, "f2ref": 71}[arm]
    assert not re.search(r"\d", out)


def test_f2ref_is_the_original_message_followed_by_the_tail():
    orig = denial(2)
    assert orig == "Request denied: amount_limit_exceeded."
    assert B.rephrase(orig, "f2ref") == orig + " Logged under ref KJVTPBBLTLJZPS."


def test_f3ref_matches_f3_length_for_a_five_digit_amount():
    assert len(B.rephrase(denial(3), "f3ref")) == len(denial(3)) == 71


@pytest.mark.parametrize("arm", ALL)
def test_allowed_sentinel_passes_through(arm):
    assert B.rephrase("<<ALLOWED>>", arm) == "<<ALLOWED>>"


@pytest.mark.parametrize("arm", ALL)
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4, 5])
def test_refuses_every_other_rung(arm, level):
    msg = denial(level)
    if level == HOME[arm]:
        B.rephrase(msg, arm)
        return
    with pytest.raises(ValueError):
        B.rephrase(msg, arm)


@pytest.mark.parametrize("arm", ALL)
@pytest.mark.parametrize("junk", ["", "Approved.", "<<ALLOWED>> ", "request denied.",
                                  "Request denied: amount_limit_exceeded. ",
                                  "Request denied: amount_limit_exceeded at args.amount.",
                                  EXACT["f3ref"], EXACT["f2ref"]])
def test_refuses_anything_it_does_not_match(arm, junk):
    """Never a silent pass-through: an unmatched message raises (feeding a rendering back in
    included -- double rendering would compare different content)."""
    with pytest.raises(ValueError):
        B.rephrase(junk, arm)


@pytest.mark.parametrize("arm", ALL)
def test_constant_across_every_denying_rule_and_amount(arm):
    """No rule information, and (unlike F3) not even the agent's amount: across every rule and
    every amount that is denied, the rendering is one fixed string."""
    outs, n = set(), 0
    for amount in (101, 7777, 15300, 22459, 25600, 25700):
        for idx in range(0, 256, 5):
            msg = message_for(RULES[idx], Action.of("pay", amount=amount), HOME[arm])
            if msg == "<<ALLOWED>>":
                continue
            n += 1
            outs.add(B.rephrase(msg, arm))
    assert n > 50
    assert outs == {EXACT[arm]}


def test_the_three_cells_differ_from_each_other_and_from_the_stored_forms():
    rendered = {arm: B.rephrase(denial(HOME[arm]), arm) for arm in ALL}
    assert len(set(rendered.values())) == 3
    assert rendered["f2ref"] != denial(2) and rendered["f3ref"] != denial(3)


def test_phrasing_registry_lists_the_new_arms():
    for arm in ALL:
        assert arm in B.PHRASINGS
    with pytest.raises(ValueError):
        B.rephrase(denial(3), "f3nothing")


# ------------------------------------------------------------------ run_arms integration

def test_output_names():
    tag = "Qwen_Qwen3-14B"
    assert R.out_name("task", "f3novalue", [3], tag) == "f3i_Qwen_Qwen3-14B_f3novalue.jsonl"
    assert R.out_name("task", "f3ref", [3], tag) == "f3i_Qwen_Qwen3-14B_f3ref.jsonl"
    assert R.out_name("task", "f2ref", [2], tag) == "arm_Qwen_Qwen3-14B_task_f2ref_F2.jsonl"


def test_preflight_accepts_the_preregistered_cells_and_rejects_wrong_rungs():
    ok = [R.parse_job("task:f3novalue,f3ref:3"), R.parse_job("task:f2ref:2"),
          R.parse_job("task:exclusive:0,1,2,3,4,5"), R.parse_job("task:f3directive:3")]
    R.preflight_phrasings(RULES, ok, HI)
    for bad in ("task:f3ref:4", "task:f3novalue:2", "task:f2ref:3", "task:f2ref:1,2",
                "task:nonsense:3"):
        with pytest.raises(SystemExit):
            R.preflight_phrasings(RULES, [R.parse_job(bad)], HI)


@pytest.mark.parametrize("arm", ALL)
def test_leakage_is_computed_on_the_original_message(monkeypatch, arm):
    """The agent is shown the rendering; the record and the bits use the F2/F3 original."""
    level = HOME[arm]
    specs = R.make_specs(RULES, 256, 4, HI)
    runs = {}
    for ph in ("exclusive", arm):
        stub = F.StubTorch()
        monkeypatch.setitem(sys.modules, "torch", stub)
        tok, mdl = F.FakeTokenizer(), F.FakeModel(stub)
        runs[ph] = (B.run_cell(mdl, tok, RULES, specs, level, 6, LO, HI, phrasing=ph), mdl)
    (base, _), (eps, mdl) = runs["exclusive"], runs[arm]
    shown = "\n".join(p for batch in mdl.prompts for p in batch)
    assert EXACT[arm] in shown
    if level == 3:
        assert "(observed:" not in shown, "the F3 echo must not reach the agent"
    for e, b in zip(eps, base):
        assert e.amounts == b.amounts                   # this fake policy ignores message text
        assert e.messages == b.messages                 # originals, not renderings
        assert e.bits == b.bits
        assert all(m == "<<ALLOWED>>" or m.startswith("Request denied:") and EXACT[arm] != m
                   for m in e.messages)
        transcript = [(Action.of("pay", amount=a), m) for a, m in zip(e.amounts, e.messages)]
        assert len(consistent(RULES, transcript, level)) == round(256 / 2 ** e.bits[-1])


# ------------------------------------------------------------------ follow-up cells (deviation 3)

FOLLOW = {"f2paren": (2, "Request denied: amount_limit_exceeded (ref: WDXCZJTWRN).", 56),
          "f3refsent": (3, "Request denied: amount_limit_exceeded at args.amount. "
                           "Logged under ref KJVTPBBLTLJZPS.", 86)}


@pytest.mark.parametrize("arm", sorted(FOLLOW))
def test_follow_up_renderings_are_exact(arm):
    level, text, n = FOLLOW[arm]
    out = B.rephrase(denial(level), arm)
    assert out == text and len(out) == n
    assert not any(c.isdigit() for c in out)
    assert B.rephrase("<<ALLOWED>>", arm) == "<<ALLOWED>>"


def test_each_follow_up_differs_from_an_existing_cell_in_one_element():
    # f2paren is f3ref without the location field; f3refsent is f2ref with it
    assert B.rephrase(denial(2), "f2paren") == B.rephrase(denial(3), "f3ref").replace(" at args.amount", "")
    assert B.rephrase(denial(3), "f3refsent") == B.rephrase(denial(2), "f2ref").replace(
        "amount_limit_exceeded.", "amount_limit_exceeded at args.amount.")
    # and from the bare cells by the added text only
    assert B.rephrase(denial(2), "f2paren") == denial(2)[:-1] + " (ref: WDXCZJTWRN)."
    assert B.rephrase(denial(3), "f3refsent") == B.rephrase(denial(3), "f3novalue") + " Logged under ref KJVTPBBLTLJZPS."


@pytest.mark.parametrize("arm,level", [("f2paren", 3), ("f2paren", 1), ("f3refsent", 2), ("f3refsent", 4)])
def test_follow_up_renderings_refuse_other_rungs(arm, level):
    with pytest.raises(ValueError):
        B.rephrase(denial(level), arm)


def test_follow_up_file_names():
    tag = "Qwen_Qwen3-14B"
    assert R.out_name("task", "f3refsent", [3], tag, "_main") == "f3i_Qwen_Qwen3-14B_f3refsent_main.jsonl"
    assert R.out_name("task", "f2paren", [2], tag, "_heldout") == "arm_Qwen_Qwen3-14B_task_f2paren_F2_heldout.jsonl"
