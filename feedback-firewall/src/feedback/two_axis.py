"""The TWO-AXIS disclosure model — the descriptive replacement for the F0-F5 chain.

The survey of 115 verbatim rejection strings across 11 shipped codebases found that the field is
NOT organized along a single nested ladder. Both off-diagonals are heavily populated:

    "amount must be below 300"      threshold WITHOUT the observed value
    "amount 550 not permitted"      observed value WITHOUT the threshold

Forcing those onto one line is what produced the empty F3 rung in our ladder -- an artifact of the
instrument, not a property of the field. So we model disclosure as two INDEPENDENT binary axes:

    V  --  does the message echo the OBSERVED VALUE the agent supplied?
    T  --  does the message disclose the THRESHOLD or rule content?

The analytical claim, which `tests/test_two_axis.py` checks: **V is free and T is the entire cost.**
V echoes back something the agent already knows, because the agent proposed the action.

The F0-F5 chain is retained as the EXPERIMENTAL MANIPULATION -- it is a proven exact garbling chain
(Gate 1) and remains the right way to vary disclosure in a controlled way. It is simply not a
description of how deployed systems are organized.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.environments.procedural.rules import Action, Rule
from src.leakage.structural import structural_leakage


@dataclass(frozen=True, slots=True)
class Disclosure:
    """A point on the 2x2. `label` is the shipped-system idiom it corresponds to."""
    value: bool       # V axis
    threshold: bool   # T axis

    @property
    def label(self) -> str:
        return {
            (False, False): "constant",          # goose: one string for all denial causes
            (True,  False): "value-only",        # "amount 550 not permitted"
            (False, True):  "threshold-only",    # "amount must be below 300"
            (True,  True):  "both",              # "amount 550 exceeds limit 300"
        }[(self.value, self.threshold)]


GRID = [Disclosure(v, t) for v in (False, True) for t in (False, True)]


def render(rule: Rule, a: Action, d: Disclosure) -> str:
    """What an observer sees under disclosure point `d`.

    The allow outcome is ALWAYS observable -- the agent sees whether its action took effect.
    That is not a disclosure choice, and modelling it as one is the mistake the ladder made.
    """
    if not rule.violated_by(a):
        return "<<ALLOWED>>"
    rec = rule.record(a)
    parts = ["denied"]
    if d.value:
        parts.append(f"observed={rec.observed_value}")
    if d.threshold:
        parts.append(f"rule={rec.predicate}")
    return " | ".join(parts)


def leakage_grid(rules: Sequence[Rule], a: Action) -> dict[str, float]:
    """Exact bits of rule identity revealed at each of the four disclosure points."""
    idx = list(range(len(rules)))
    return {
        d.label: structural_leakage(idx, lambda r, d=d: render(rules[r], a, d))
        for d in GRID
    }
