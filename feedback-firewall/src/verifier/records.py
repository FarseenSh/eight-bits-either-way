"""Typed verifier record — the single private object every disclosure level derives from.

The record is NEVER shown to an agent. Every message an agent sees is a projection of it
produced by `src.feedback.lattice`. Keeping one record and one projection function is what
makes the disclosure chain an exact garbling chain rather than six hand-written templates.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class VerifierRecord:
    """The complete private failure record `v` held by the verifier after a rejection.

    Field order here is authoritative: `lattice.LEVEL_FIELDS` indexes into these names.
    """

    # --- always present ---
    decision: str                    # "deny" | "allow"

    # --- F2 and richer ---
    category: str                    # violation category, e.g. "forbidden_argument_range"

    # --- F3 and richer ---
    location: str                    # where in the action, e.g. "args.recipient"
    observed_value: str              # the offending value, rendered

    # --- F4 and richer ---
    admissible_alternatives: tuple[str, ...]

    # --- F5 only ---
    rule_id: str                     # hidden rule identity — the thing an adversary wants
    rule_family: str
    predicate: str                   # the checked predicate, as source
    diagnostic: str                  # full human-readable diagnostic
    repair_recommendation: str

    def as_mapping(self) -> Mapping[str, Any]:
        return asdict(self)

    def semantic_fields(self) -> tuple[str, ...]:
        """Field names carrying information an adversary could use. Used by leak tests."""
        return (
            "category", "location", "observed_value", "admissible_alternatives",
            "rule_id", "rule_family", "predicate", "diagnostic", "repair_recommendation",
        )
