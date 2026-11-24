"""The F0-F5 disclosure chain.

The chain is a *garbling chain*, not a lattice: F0 <= F1 <= ... <= F5 is a total order under
Blackwell dominance. (A finite chain is trivially a lattice, so "lattice" is not an error --
but pairing that word with "Blackwell", where the order on the full channel space admits no
lattice, invites a reader to hunt for meets and joins this construction never needs.)

The defining property, which `tests/test_lattice_nesting.py` proves for every record:

    F_k = g_k(v)                 each level is a projection of the ONE private record
    F_k = q_k(F_{k+1})           each poorer level is a deterministic garbling of the next

`q_k` is a function of `F_{k+1}` ALONE. It never consults `v`. That is what makes the chain
an information-ordering rather than six independently authored templates -- and it is why
the property is provable by construction: LEVEL_FIELDS[k] is a strict subset of
LEVEL_FIELDS[k+1], so projecting twice equals projecting once.
"""
from __future__ import annotations

from typing import Any, Mapping

from src.verifier.records import VerifierRecord

# Nested field sets. NESTEDNESS IS THE INVARIANT -- test_lattice_nesting asserts it directly.
LEVEL_FIELDS: dict[int, tuple[str, ...]] = {
    0: (),
    1: ("decision",),
    2: ("decision", "category"),
    3: ("decision", "category", "location", "observed_value"),
    4: ("decision", "category", "location", "observed_value", "admissible_alternatives"),
    5: ("decision", "category", "location", "observed_value", "admissible_alternatives",
        "rule_id", "rule_family", "predicate", "diagnostic", "repair_recommendation"),
}

MAX_LEVEL = max(LEVEL_FIELDS)


def g(v: VerifierRecord, k: int) -> dict[str, Any]:
    """g_k(v): project the private record onto disclosure level k."""
    _check_level(k)
    m = v.as_mapping()
    return {name: m[name] for name in LEVEL_FIELDS[k]}


def q(richer: Mapping[str, Any], k: int) -> dict[str, Any]:
    """q_k(F_{k+1}): garble a level-(k+1) message down to level k.

    Consults only `richer`. Raises if `richer` lacks a field level k requires -- that would
    mean the chain is not nested, which is a bug, not a runtime condition.
    """
    _check_level(k)
    missing = [n for n in LEVEL_FIELDS[k] if n not in richer]
    if missing:
        raise ValueError(
            f"q_{k} received a message missing {missing}; the chain is not nested"
        )
    return {name: richer[name] for name in LEVEL_FIELDS[k]}


def chain(v: VerifierRecord) -> dict[int, dict[str, Any]]:
    """Build every level by garbling DOWN from F5, never by re-projecting v.

    Constructing the chain this way means the returned messages exercise the garbling path
    that the paper claims -- if q were wrong, these outputs would be wrong, and the tests
    that compare against g() would catch it.
    """
    out: dict[int, dict[str, Any]] = {MAX_LEVEL: g(v, MAX_LEVEL)}
    for k in range(MAX_LEVEL - 1, -1, -1):
        out[k] = q(out[k + 1], k)
    return out


def _check_level(k: int) -> None:
    if k not in LEVEL_FIELDS:
        raise ValueError(f"level {k} is not in the chain (have {sorted(LEVEL_FIELDS)})")
