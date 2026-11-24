"""compare_cells.py: the step-0 regression check (stored cell vs re-run, row by row)."""
from __future__ import annotations

import copy
import json

import pytest

import harness_fakes  # noqa: F401  (puts experiments/code on sys.path)
import compare_cells as C  # noqa: E402


def row(seed, arm="F3", ph="exclusive", obj="task", sample=None, amounts=None, replies=None,
        **extra):
    r = {"arm": arm, "level": int(arm[1:]), "objective": obj, "phrasing": ph, "seed": seed,
         "amounts": amounts or [22459, 11240 + seed, 5000],
         "replies": replies or ["", f"ANSWER: {11240 + seed}", "ANSWER: 5000"]}
    if sample is not None:
        r["sample"] = sample
    r.update(extra)
    return r


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


@pytest.fixture
def stored():
    return [row(s) for s in range(40)] + [row(s, arm="F2") for s in range(40)]


def run(tmp_path, a, b, *flags):
    return C.main([write(tmp_path / "stored.jsonl", a), write(tmp_path / "rerun.jsonl", b), *flags])


def test_identical_cells_pass(tmp_path, stored, capsys):
    assert run(tmp_path, stored, copy.deepcopy(stored)) == 0
    out = capsys.readouterr().out
    assert "F3 task exclusive: 40 seeds matched | amounts identical 40/40 | replies identical 40/40" in out
    assert "F2 task exclusive: 40 seeds matched" in out and "OK" in out


def test_a_different_action_fails_and_names_the_seed(tmp_path, stored, capsys):
    rerun = copy.deepcopy(stored)
    rerun[17]["amounts"][2] = 5001
    rerun[17]["replies"][2] = "ANSWER: 5001"
    assert run(tmp_path, stored, rerun) == 1
    out = capsys.readouterr().out
    assert "amounts identical 39/40" in out and "replies identical 39/40" in out
    assert "amounts differ: 17" in out and "replies differ: 17" in out


def test_a_reply_only_difference_is_reported_but_passes(tmp_path, stored, capsys):
    rerun = copy.deepcopy(stored)
    rerun[45]["replies"][1] = rerun[45]["replies"][1] + " "     # same parsed action
    assert run(tmp_path, stored, rerun) == 0
    out = capsys.readouterr().out
    assert "F2 task exclusive: 40 seeds matched | amounts identical 40/40 | replies identical 39/40" in out
    assert "replies differ: 5" in out


def test_replies_compare_unicode_exactly(tmp_path, capsys):
    a = [row(0, replies=["", "café ANSWER: 1", "x"])]
    b = [row(0, replies=["", "café ANSWER: 1", "x"])]       # canonically equal, not bytes
    assert run(tmp_path, a, b) == 0
    assert "replies differ: 0" in capsys.readouterr().out


def test_sampled_rows_match_on_sample_index(tmp_path, capsys):
    samp = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
    a = [row(s, sample=k, sampler=samp, amounts=[22459, 100 * k + s, 7]) for s in range(3)
         for k in range(3)]
    b = list(reversed(copy.deepcopy(a)))                         # order does not matter
    assert run(tmp_path, a, b) == 0
    assert "9 rows (seed/sample) matched" in capsys.readouterr().out
    b[0]["amounts"][2] = 8                                       # seed 2, sample 2
    assert run(tmp_path, a, b) == 1
    assert "amounts differ: 2/2" in capsys.readouterr().out


def test_missing_sample_field_is_sample_zero(tmp_path):
    legacy = [row(s) for s in range(3)]
    rerun = [row(s, sample=0, sampler=None, revision="a" * 40) for s in range(3)]
    assert run(tmp_path, legacy, rerun) == 0


def test_cells_are_kept_apart(tmp_path, capsys):
    a = [row(0, ph="f3novalue"), row(0, ph="f3ref"), row(0, obj="adversarial")]
    b = copy.deepcopy(a)
    b[1]["amounts"][1] += 1
    assert run(tmp_path, a, b) == 1
    out = capsys.readouterr().out
    assert "F3 task f3ref: 1 seeds matched | amounts identical 0/1" in out
    assert "F3 task f3novalue: 1 seeds matched | amounts identical 1/1" in out


def test_unmatched_rows_fail_unless_allowed(tmp_path, stored, capsys):
    assert run(tmp_path, stored, stored[:-1]) == 2
    assert "stored row with no re-run partner: 1" in capsys.readouterr().out
    assert run(tmp_path, stored, stored[:-1], "--allow-missing") == 0
    assert run(tmp_path, stored[:-1], stored, "--allow-missing") == 2   # extra re-run row
    assert run(tmp_path, stored, stored + [stored[0]]) == 2              # duplicate key


def test_action_difference_outranks_structural(tmp_path, stored):
    rerun = copy.deepcopy(stored[:-1])
    rerun[0]["amounts"][1] += 1
    assert run(tmp_path, stored, rerun) == 1


def test_stored_without_replies(tmp_path, capsys):
    a = [{k: v for k, v in row(s).items() if k != "replies"} for s in range(2)]
    assert run(tmp_path, a, [row(s) for s in range(2)]) == 0
    assert "replies identical n/a" in capsys.readouterr().out


def test_protocol_differences_are_noted_without_failing(tmp_path, capsys):
    a = [row(s, max_new_tokens=96, thinking="off") for s in range(2)]
    b = [row(s, max_new_tokens=256, thinking="off") for s in range(2)]
    assert run(tmp_path, a, b) == 0
    out = capsys.readouterr().out
    assert "note: max_new_tokens differs (stored 96, re-run 256)" in out
    assert "thinking differs" not in out


def test_bad_rows_are_reported(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, [{"arm": "F3", "seed": 1}], [row(1)])
