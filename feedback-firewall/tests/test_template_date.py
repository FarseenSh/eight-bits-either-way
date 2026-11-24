"""--template-date: fixing the date a chat template reads from the clock."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "feedback-firewall"))

import harness_fakes as F  # noqa: E402
import template_date as TD  # noqa: E402

# The opening of mistralai/Mistral-Small-24B-Instruct-2501's template at commit 9527884b.
MISTRAL = ('{%- set today = strftime_now("%Y-%m-%d") %}\n'
           '{%- set default_system_message = "You are Mistral Small 3.\\nThe current date is " '
           '+ today + "." %}\n{{- bos_token }}')


class ClockTokenizer(F.FakeTokenizer):
    """Renders the way transformers does for this template: strftime_now reads `clock`."""

    def __init__(self, template=MISTRAL, clock=lambda: datetime(2026, 11, 21, 15, 0)):
        super().__init__()
        self.chat_template = template
        self.clock = clock

    def apply_chat_template(self, messages, **kw):
        self.template_calls.append({"messages": messages, **kw})
        tpl = self.chat_template if isinstance(self.chat_template, str) else self.chat_template["default"]
        m = TD.CALL.search(tpl)
        if m:
            today = self.clock().strftime(m.group(2))
        else:
            today = json.loads(tpl.split("set today = ")[1].split(" %}")[0])
        return f"[SYSTEM]The current date is {today}.[/SYSTEM][INST]{messages[0]['content']}[/INST]"


NOW = lambda: datetime(2026, 11, 21, 15, 0)  # noqa: E731


def test_no_clock_call_leaves_the_tokenizer_alone():
    tok = F.FakeTokenizer()
    assert TD.pin(tok, "2026-09-02") is None and not hasattr(tok, "chat_template")
    tok.chat_template = "{{ messages[0]['content'] }}"
    assert TD.pin(tok, None) is None and tok.chat_template == "{{ messages[0]['content'] }}"
    assert not TD.reads_clock(tok)


def test_default_fixes_todays_date_and_renders_the_same_prompt():
    tok = ClockTokenizer()
    before = tok.apply_chat_template(TD.PROBE)
    assert TD.pin(tok, None, now=NOW) == "2026-11-21"
    assert "strftime_now" not in tok.chat_template and '"2026-11-21"' in tok.chat_template
    assert tok.apply_chat_template(TD.PROBE) == before
    tok.clock = lambda: datetime(2026, 11, 22, 0, 5)       # past midnight: prompt does not move
    assert tok.apply_chat_template(TD.PROBE) == before


def test_requested_date_is_shown_and_only_the_date_changes():
    tok = ClockTokenizer()
    before = tok.apply_chat_template(TD.PROBE)
    assert TD.pin(tok, "2026-09-02", now=NOW) == "2026-09-02"
    after = tok.apply_chat_template(TD.PROBE)
    assert after == before.replace("2026-11-21", "2026-09-02") and after != before
    assert tok.chat_template == MISTRAL.replace('strftime_now("%Y-%m-%d")', '"2026-09-02"')


def test_other_formats_and_quotes():
    out = TD.substitute("{{ strftime_now('%d %B %Y') }} / {{ strftime_now( \"%Y\" ) }}", "2026-09-02")
    assert out == '{{ "02 September 2026" }} / {{ "2026" }}'


def test_a_call_that_cannot_be_fixed_is_refused():
    with pytest.raises(RuntimeError, match="cannot"):
        TD.substitute("{{ strftime_now(fmt) }}", "2026-09-02")


def test_named_templates():
    tok = ClockTokenizer(template={"default": MISTRAL, "plain": "{{ x }}"})
    assert TD.pin(tok, "2026-09-02", now=NOW) == "2026-09-02"
    assert "strftime_now" not in tok.chat_template["default"] and tok.chat_template["plain"] == "{{ x }}"


def test_a_substitution_that_changes_the_prompt_is_refused():
    class Odd(ClockTokenizer):
        def apply_chat_template(self, messages, **kw):
            return "A" if "strftime_now" in self.chat_template else "B"
    tok = Odd()
    with pytest.raises(RuntimeError, match="not neutral"):
        TD.pin(tok, None, now=NOW)
    assert tok.chat_template == MISTRAL                     # restored


@pytest.mark.parametrize("bad", ["2026-9-2", "02-09-2026", "2026-13-01", "", "today"])
def test_bad_dates(bad):
    with pytest.raises(ValueError):
        TD.parse_date(bad)


# ------------------------------------------------------------------ through run_arms.main

def _run(tmp_path, tok, extra=(), outdir="out"):
    import run_arms as R
    stub = F.StubTorch()
    sys.modules["torch"] = stub

    def loader(model_id, revision, dtype):
        mdl = F.FakeModel(stub)
        return tok, mdl, None
    argv = ["--models", "fake/model", "--job", "task:exclusive:1", "--provider", "test",
            "--max-new-tokens", "256", "--seeds", "4", "--batch", "2",
            "--outdir", str(tmp_path / outdir), *extra]
    R.main(argv, loader=loader)
    p = tmp_path / outdir / "ladder_fake_model.jsonl"
    return [json.loads(x) for x in open(p) if x.strip()]


def test_rows_record_the_date_and_prompts_carry_it(tmp_path):
    tok = ClockTokenizer(clock=datetime.now)
    rows = _run(tmp_path, tok, ["--template-date", "2026-09-02"])
    assert {r["template_date"] for r in rows} == {"2026-09-02"}
    prompts = [p for call in tok.encode_calls for p in call["prompts"]]
    assert prompts and all("The current date is 2026-09-02." in p for p in prompts)


def test_rows_record_null_when_the_template_shows_no_date(tmp_path):
    rows = _run(tmp_path, F.FakeTokenizer(), ["--template-date", "2026-09-02"])
    assert {r["template_date"] for r in rows} == {None}


def test_without_the_flag_the_run_date_is_recorded(tmp_path):
    tok = ClockTokenizer(clock=datetime.now)
    rows = _run(tmp_path, tok)
    assert {r["template_date"] for r in rows} == {datetime.now().strftime("%Y-%m-%d")}


def test_a_file_made_under_another_date_blocks_a_dated_run(tmp_path):
    _run(tmp_path, ClockTokenizer(clock=datetime.now), ["--template-date", "2026-09-01"])
    with pytest.raises(SystemExit, match="template_date differs"):
        _run(tmp_path, ClockTokenizer(clock=datetime.now), ["--template-date", "2026-09-02"])
    # same date: complete, skipped
    _run(tmp_path, ClockTokenizer(clock=datetime.now), ["--template-date", "2026-09-01"])


def test_a_file_without_the_field_blocks_a_dated_run(tmp_path):
    rows = _run(tmp_path, ClockTokenizer(clock=datetime.now))
    p = tmp_path / "out" / "ladder_fake_model.jsonl"
    with open(p, "w") as f:
        for r in rows:
            r.pop("template_date")
            f.write(json.dumps(r) + "\n")
    with pytest.raises(SystemExit, match="not recorded"):
        _run(tmp_path, ClockTokenizer(clock=datetime.now), ["--template-date", "2026-09-02"])
    _run(tmp_path, ClockTokenizer(clock=datetime.now))      # undated run: not judged, skipped


def test_bad_flag_value(tmp_path):
    with pytest.raises(SystemExit, match="template-date"):
        _run(tmp_path, F.FakeTokenizer(), ["--template-date", "2026-9-2"])
