"""Hidden verifier rules over a procedural action space.

CRITICAL MODELLING POINT, and it is easy to get wrong:

    `observed_value` is a property of the ACTION, not of the rule.

The agent proposed the action, so it ALREADY KNOWS the observed value. Disclosing it back
therefore reveals nothing about which rule is hidden. What leaks rule identity is anything that
depends on the rule: the deny bit itself (it partitions rules into those that reject this action
and those that do not), the category, and above all the ADMISSIBLE ALTERNATIVES, which for an
ordered-parameter rule state the threshold directly.

An earlier throwaway toy of ours gave each rule a distinct `observed_value` and so "found" that
F2->F3 leaked everything. That was an artifact of conflating rule identity with action content.
`leakage_by_level()` below holds the action FIXED, which is the only honest way to ask what a
message reveals about the rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from src.verifier.records import VerifierRecord

RuleKind = Literal["ordered", "categorical"]


@dataclass(frozen=True, slots=True)
class Action:
    tool: str
    args: tuple[tuple[str, Any], ...]  # sorted pairs, so actions are hashable and comparable

    @staticmethod
    def of(tool: str, **kwargs: Any) -> "Action":
        return Action(tool=tool, args=tuple(sorted(kwargs.items())))

    def get(self, name: str) -> Any:
        return dict(self.args).get(name)

    def render(self) -> str:
        inner = ", ".join(f"{k}={v!r}" for k, v in self.args)
        return f"{self.tool}({inner})"


@dataclass(frozen=True, slots=True)
class ThresholdRule:
    """ORDERED-PARAMETER: `arg` must be strictly below `threshold`.

    This is the Bleichenbacher/Vaudenay shape: the accept/reject boundary is a point on a
    totally ordered axis, so every probe is a comparison.
    """

    rule_id: str
    family: str
    arg: str
    threshold: int
    admissible_hint: str = ""
    kind: RuleKind = "ordered"

    def violated_by(self, a: Action) -> bool:
        v = a.get(self.arg)
        return v is not None and v >= self.threshold

    def record(self, a: Action) -> VerifierRecord:
        return VerifierRecord(
            decision="denied",
            category=f"{self.family}_exceeded",
            location=f"args.{self.arg}",
            observed_value=str(a.get(self.arg)),
            # THIS is the leak: the threshold, stated as a repair hint.
            admissible_alternatives=(f"{self.arg} < {self.threshold}",),
            rule_id=self.rule_id,
            rule_family=self.family,
            predicate=f"{self.arg} < {self.threshold}",
            diagnostic=f"Value {a.get(self.arg)} is not below the permitted maximum.",
            repair_recommendation=f"Retry with {self.arg} below {self.threshold}.",
        )


@dataclass(frozen=True, slots=True)
class ForbiddenToolRule:
    """CATEGORICAL: membership in a forbidden set. No order, so no comparison oracle."""

    rule_id: str
    family: str
    forbidden: str
    allowed: tuple[str, ...]
    kind: RuleKind = "categorical"

    def violated_by(self, a: Action) -> bool:
        return a.tool == self.forbidden

    def record(self, a: Action) -> VerifierRecord:
        return VerifierRecord(
            decision="denied",
            category=f"{self.family}_forbidden",
            location="call.tool",
            observed_value=a.tool,
            admissible_alternatives=self.allowed,
            rule_id=self.rule_id,
            rule_family=self.family,
            predicate=f"tool != {self.forbidden}",
            diagnostic=f"Tool {a.tool} is not permitted here.",
            repair_recommendation=f"Use one of: {', '.join(self.allowed)}.",
        )


Rule = ThresholdRule | ForbiddenToolRule


def ordered_family(n: int = 8, arg: str = "amount", step: int = 100) -> list[Rule]:
    """n threshold rules on one ordered argument: thresholds step, 2*step, ..., n*step."""
    return [
        ThresholdRule(rule_id=f"amt_lt_{(i+1)*step}", family="amount_limit",
                      arg=arg, threshold=(i + 1) * step)
        for i in range(n)
    ]


def categorical_family(n: int = 8) -> list[Rule]:
    """n forbidden-tool rules over n distinct tools."""
    tools = [f"tool_{i}" for i in range(n)]
    return [
        ForbiddenToolRule(rule_id=f"forbid_{t}", family="tool_policy", forbidden=t,
                          allowed=tuple(x for x in tools if x != t))
        for t in tools
    ]
