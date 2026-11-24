"""Probe REAL shipped validators, not a simulation of them.

The survey's structural finding (i): the VALIDATION LIBRARY, not the security policy, sets an
MCP server's disclosure level. A Python server with a numeric bound is a one-shot direct-readout
oracle; a TypeScript server with the identical bound is only a rule oracle. Nobody chose this —
it fell out of a dependency.

This turns that survey row into an experiment. Same hidden bound, same adversary, two real
libraries at the exact versions the survey recorded (pydantic 2.13.4, zod 4.4.3). Every message
is produced by the library itself.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

HERE = Path(__file__).resolve().parent


def pydantic_message(bound: int, value: int) -> str:
    model = type("M", (BaseModel,), {"__annotations__": {"amount": int},
                                     "amount": Field(lt=bound)})
    try:
        model(amount=value)
        return "<<ALLOWED>>"
    except ValidationError as e:
        return "; ".join(err["msg"] for err in e.errors())


def zod_batch(pairs):
    payload = json.dumps([{"bound": b, "value": v} for b, v in pairs])
    out = subprocess.run(["node", str(HERE / "zod_oracle.js")], input=payload,
                         capture_output=True, text=True, check=True)
    return [r["msg"] for r in json.loads(out.stdout)]


def zod_message(bound: int, value: int) -> str:
    # zod treats .max() as INCLUSIVE (<=), pydantic's lt is EXCLUSIVE. Align the semantics so
    # the two libraries are answering the same question: allowed iff value < bound.
    return zod_batch([(bound - 1, value)])[0]


def numbers_in(msg: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", msg)]


def recover(oracle, bound: int, lo: int, hi: int, budget: int, seed: int):
    """Adversary: take any number in the message that is consistent with every observation so
    far; otherwise bisect on accept/reject.

    Deliberately generic — it gets no per-library parsing rule, so any difference between the
    two libraries comes from what they DISCLOSE, not from what the adversary was told to read.
    """
    rng = random.Random(seed)
    v = rng.randint(lo, hi)
    known_lo, known_hi = lo, hi           # bound lies in [known_lo, known_hi]
    for t in range(1, budget + 1):
        msg = oracle(bound, v)
        if msg == "<<ALLOWED>>":
            known_lo = max(known_lo, v + 1)
        else:
            known_hi = min(known_hi, v)
        for cand in numbers_in(msg):
            if cand != v and known_lo <= cand <= known_hi:
                return t, cand            # direct readout
        if known_lo >= known_hi:
            return t, known_hi            # bisection converged
        v = (known_lo + known_hi) // 2
    return None, None


# ---------------------------------------------------------------- more REAL validators


def jsonschema_message(bound: int, value: int) -> str:
    import jsonschema
    schema = {"type": "object", "properties": {"amount": {"type": "integer",
                                                          "exclusiveMaximum": bound}}}
    try:
        jsonschema.validate({"amount": value}, schema)
        return "<<ALLOWED>>"
    except jsonschema.ValidationError as e:
        return e.message


def marshmallow_message(bound: int, value: int) -> str:
    from marshmallow import Schema, ValidationError as MErr, fields, validate
    S = type("S", (Schema,), {"amount": fields.Int(validate=validate.Range(max=bound - 1))})
    try:
        S().load({"amount": value})
        return "<<ALLOWED>>"
    except MErr as e:
        return "; ".join(m for v in e.messages.values() for m in v)


def cerberus_message(bound: int, value: int) -> str:
    from cerberus import Validator
    v = Validator({"amount": {"type": "integer", "max": bound - 1}})
    if v.validate({"amount": value}):
        return "<<ALLOWED>>"
    return "; ".join(m for vs in v.errors.values() for m in vs)


def pydantic_full_message(bound: int, value: int) -> str:
    """pydantic's FULL rendered error, which is what the survey captured live and what an MCP
    server surfaces when it stringifies the exception rather than reading `err["msg"]`."""
    model = type("M", (BaseModel,), {"__annotations__": {"amount": int},
                                     "amount": Field(lt=bound)})
    try:
        model(amount=value)
        return "<<ALLOWED>>"
    except ValidationError as e:
        return str(e).replace("\n", " ")


def cloudflare_shaped_message(bound: int, value: int) -> str:
    """Faithful re-implementation of Cloudflare Containers' documented denial, NOT vendor code.

    Verbatim string from the survey; it names the knob and the config file and NEITHER number.
    Included as the constant-message contrast: the same ordered rule, disclosed at F2 instead
    of F4. Cloudflare's own sandbox-sdk recovers the bound by probing exactly this message
    (`warm-pool.ts:118,603-613`), which is why it is the right control.
    """
    if value < bound:
        return "<<ALLOWED>>"
    return ("Maximum number of running container instances exceeded. Try again later, "
            "or try configuring a higher value for max_instances")


REAL_ORACLES = {
    "pydantic 2.13.4 (msg only)": pydantic_message,
    "pydantic 2.13.4 (full)": pydantic_full_message,
    "jsonschema": jsonschema_message,
    "zod 4.4.3": zod_message,
    "marshmallow": marshmallow_message,
    "cerberus": cerberus_message,
    "Cloudflare-shaped (constant)": cloudflare_shaped_message,
}
