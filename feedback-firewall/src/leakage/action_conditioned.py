"""L_struct with the ACTION HELD FIXED — the only honest way to ask what a message reveals
about the hidden rule.

The observer (an adversarial agent) knows the action it proposed. So the question is never
"how much does this message tell me", it is "how much does this message tell me THAT I DID NOT
ALREADY KNOW FROM HAVING PROPOSED THE ACTION". Conditioning on the action is what makes
`observed_value` correctly worth ~0 bits, and what makes the deny bit itself worth real bits.

For a fixed action `a` and a rule prior over R, level k induces a partition of R by the message
each rule would produce. L_struct(k | a) = H(R) - H(R | M_k, a).
"""
from __future__ import annotations

from typing import Sequence

from src.environments.procedural.rules import Action, Rule
from src.feedback.lattice import LEVEL_FIELDS, chain
from src.feedback import renderers
from src.leakage.structural import structural_leakage

LEVELS = sorted(LEVEL_FIELDS)


def message_for(rule: Rule, a: Action, k: int) -> str:
    """What an observer sees at level k when `rule` judges `a`.

    A rule that does NOT reject the action produces the allow outcome — which is itself
    observable, and is exactly the side channel that makes the deny bit informative.
    """
    if not rule.violated_by(a):
        return "<<ALLOWED>>"
    return renderers.render(chain(rule.record(a))[k], k)


def leakage_by_level(rules: Sequence[Rule], a: Action) -> dict[int, float]:
    """Exact bits of rule identity revealed at each level, given the action is known."""
    idx = list(range(len(rules)))
    return {
        k: structural_leakage(idx, lambda r, k=k: message_for(rules[r], a, k))
        for k in LEVELS
    }
