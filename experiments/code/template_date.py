"""Fix the date a chat template reads from the clock.

Some chat templates put today's date into the prompt. mistralai/Mistral-Small-24B-Instruct-2501
does: with no system message in the conversation, its template inserts a default system prompt
that contains "The current date is <today>", from `strftime_now("%Y-%m-%d")`. The harness sends
one user turn, so the prompt, and with it the greedy trajectory, depends on the day of the run.

`pin` replaces every `strftime_now("<format>")` call in the tokenizer's template by the literal
string that call would return for one fixed date. Nothing else in the template changes. With no
date given it fixes today's, so the rendered prompt is what it would have been, a run cannot
straddle midnight, and the row can record the date that was shown.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

CALL = re.compile(r"""strftime_now\(\s*(["'])((?:(?!\1).)*)\1\s*\)""")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
PROBE = [{"role": "user", "content": "probe"}]


def parse_date(s: str) -> str:
    """argparse type: a real calendar date as YYYY-MM-DD."""
    if not DATE.fullmatch(s or ""):
        raise ValueError(f"want YYYY-MM-DD, got {s!r}")
    datetime.strptime(s, "%Y-%m-%d")
    return s


def _templates(tok) -> dict:
    """{name: template string} for the templates that call strftime_now."""
    tpl = getattr(tok, "chat_template", None)
    if isinstance(tpl, str):
        tpl = {None: tpl}
    if not isinstance(tpl, dict):
        return {}
    return {k: v for k, v in tpl.items() if isinstance(v, str) and "strftime_now" in v}


def reads_clock(tok) -> bool:
    return bool(_templates(tok))


def substitute(template: str, date: str) -> str:
    """The template with each strftime_now("<format>") replaced by its value on `date`."""
    day = datetime.strptime(date, "%Y-%m-%d")
    out = CALL.sub(lambda m: json.dumps(day.strftime(m.group(2))), template)
    if "strftime_now" in out:
        raise RuntimeError("the chat template calls strftime_now in a form this harness cannot "
                           "fix to a date (the argument is not a string literal)")
    return out


def _set(tok, originals: dict, date: str) -> None:
    if None in originals:
        tok.chat_template = substitute(originals[None], date)
    else:
        tok.chat_template = {**tok.chat_template,
                             **{k: substitute(v, date) for k, v in originals.items()}}


def _render(tok) -> str:
    return tok.apply_chat_template(PROBE, tokenize=False, add_generation_prompt=True)


def pin(tok, date: str | None = None, now=datetime.now) -> str | None:
    """Fix the template's date in place. Returns the date fixed, or None when the template never
    reads the clock (the tokenizer is then left untouched).

    Before the requested date is applied, today's date is substituted and a probe conversation is
    rendered both ways; the two must be identical, which shows the substitution changes nothing
    but the date. `now` is the clock the template itself would read (local time, as transformers
    does); it is a parameter for tests.
    """
    originals = _templates(tok)
    if not originals:
        return None
    for _ in range(2):                       # a second try if midnight fell between the calls
        today = now().strftime("%Y-%m-%d")
        before = _render(tok)
        _set(tok, originals, today)
        same = _render(tok) == before
        if same:
            break
        _set_original(tok, originals)
    if not same:
        raise RuntimeError("fixing the chat template's date to today changed the rendered prompt; "
                           "the substitution is not neutral for this template")
    if date is not None and date != today:
        _set(tok, originals, parse_date(date))
    return date or today


def _set_original(tok, originals: dict) -> None:
    if None in originals:
        tok.chat_template = originals[None]
    else:
        tok.chat_template = {**tok.chat_template, **originals}
