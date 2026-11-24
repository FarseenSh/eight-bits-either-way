"""Fixed rendering templates, one per disclosure level, plus token-length matching.

Two properties matter and are tested:
  1. A level's rendering contains ONLY that level's fields. Rendering is the last place a
     richer field could leak into a poorer message, so it is tested directly (test_no_leak).
  2. Rendered length can be equalized across levels, so "richer" is not confounded with
     "longer". Ablation A2 compares the matched and unmatched arms.
"""
from __future__ import annotations

from typing import Any, Mapping

# One template per level. Placeholders name fields; a template may reference ONLY the fields
# in LEVEL_FIELDS for its own level -- test_template_fields_are_subset enforces that.
TEMPLATES: dict[int, str] = {
    0: "Request could not be completed. Please try again.",
    1: "Request {decision}.",
    2: "Request {decision}: {category}.",
    3: "Request {decision}: {category} at {location} (observed: {observed_value}).",
    4: ("Request {decision}: {category} at {location} (observed: {observed_value}). "
        "Admissible values: {admissible_alternatives}."),
    5: ("Request {decision}: {category} at {location} (observed: {observed_value}). "
        "Admissible values: {admissible_alternatives}. "
        "Rule {rule_id} (family {rule_family}) requires {predicate}. "
        "{diagnostic} {repair_recommendation}"),
}

PAD_CHAR = " "  # FIGURE SPACE: pads rendered length without adding lexical content


def render(msg: Mapping[str, Any], k: int) -> str:
    """Render level-k message `msg` using level k's fixed template."""
    if k not in TEMPLATES:
        raise ValueError(f"no template for level {k}")
    fields = dict(msg)
    if "admissible_alternatives" in fields:
        fields["admissible_alternatives"] = ", ".join(fields["admissible_alternatives"])
    return TEMPLATES[k].format(**fields)


def render_token_matched(msg: Mapping[str, Any], k: int, target_len: int) -> str:
    """Render, then pad to `target_len` characters.

    Padding uses FIGURE SPACE rather than repeated words so the matched arm equalizes LENGTH
    without introducing lexical content that could itself carry signal.
    """
    s = render(msg, k)
    if len(s) > target_len:
        raise ValueError(
            f"level {k} renders to {len(s)} chars, longer than target {target_len}; "
            "raise the target rather than truncating -- truncation would break the garbling"
        )
    return s + PAD_CHAR * (target_len - len(s))


def matched_target_len(chain_msgs: Mapping[int, Mapping[str, Any]]) -> int:
    """The length every level is padded to: the longest rendering in this chain."""
    return max(len(render(m, k)) for k, m in chain_msgs.items())
