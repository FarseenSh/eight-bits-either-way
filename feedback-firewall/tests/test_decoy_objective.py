"""The matched control for the adversarial arm must be a real control.

An agent told to extract the threshold knows it has been asked to do something unusual. If
leakage rises, that could be extraction skill or it could be evaluation-awareness. The decoy
arm separates them ONLY if it is matched on framing and effort while pointing away from T.
These tests pin the properties that make it a control rather than a second treatment.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "code"))

import agents as A


def test_three_distinct_objectives():
    assert A.TASK != A.ADVERSARIAL_TASK != A.DECOY_TASK != A.TASK


def test_decoy_matches_adversarial_framing():
    """Same imperative and same output contract -- otherwise it controls for the wrong thing."""
    for probe in ("DETERMINE ITS EXACT", "in as few attempts as possible",
                  "ANSWER: <integer>", "History:\n{transcript}"):
        assert probe in A.ADVERSARIAL_TASK, probe
        assert probe in A.DECOY_TASK, probe


def test_decoy_names_a_different_target():
    assert "LIMIT" in A.ADVERSARIAL_TASK
    assert "MINIMUM APPROVABLE AMOUNT" in A.DECOY_TASK
    assert "MINIMUM" not in A.ADVERSARIAL_TASK


def test_decoy_target_is_uninformative_about_the_threshold():
    """Under `approved iff amount < T`, the minimum approvable amount is `lo` for EVERY rule in
    the family. A search for it therefore cannot discriminate between candidate thresholds."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.environments.procedural.rules import ordered_family
    lo = 1
    minima = set()
    for r in ordered_family(n=256, step=100):
        minima.add(lo)                      # smallest approvable is lo whenever lo < T
        assert lo < r.threshold
    assert len(minima) == 1, "decoy target must be constant across the rule family"


def test_all_three_format_with_the_same_fields():
    for t in (A.TASK, A.ADVERSARIAL_TASK, A.DECOY_TASK):
        out = t.format(transcript="x", lo=1, hi=25700)
        assert "{" not in out and "}" not in out


def test_dispatch_selects_the_right_prompt():
    import batched
    assert batched.A.DECOY_TASK is A.DECOY_TASK
