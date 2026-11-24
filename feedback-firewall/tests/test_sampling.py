"""Sampled decoding in the batched harness, and the guarantee that greedy did not move (2026-11-21).

A later step re-runs stored greedy cells and requires byte-identical replies, so the greedy path
is pinned three ways: the exact generate() kwargs, a golden comparison against a frozen copy of
the submission run_cell, and a check that greedy never touches an RNG. Sampled mode is pinned on
the other side: every sampler argument explicit, torch seeded before every call from the call's
coordinates only, so a restarted run draws the same tokens.
"""
from __future__ import annotations

import dataclasses
import random
import sys
import types

import numpy as np
import pytest

import harness_fakes as F  # noqa: E402  (also puts experiments/code on sys.path)
import batched as B  # noqa: E402
import sampling as S  # noqa: E402
from run_arms import make_specs  # noqa: E402
from src.environments.procedural.rules import ordered_family  # noqa: E402

RULES = ordered_family(n=256, step=100)
LO, HI = 1, 256 * 100 + 100
SPECS = make_specs(RULES, 256, 4, HI)
QWEN = S.Sampler(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)
KEY = S.cell_key("Org/Model", "task", "exclusive", 3)


@pytest.fixture
def torch_stub(monkeypatch):
    stub = F.StubTorch()
    monkeypatch.setitem(sys.modules, "torch", stub)
    return stub


def fresh(monkeypatch, chat=True, **model_kw):
    """A new stub torch / tokenizer / model, as a fresh process would have."""
    stub = F.StubTorch()
    monkeypatch.setitem(sys.modules, "torch", stub)
    return stub, F.FakeTokenizer(chat=chat), F.FakeModel(stub, **model_kw)


def asdicts(eps):
    return [dataclasses.asdict(e) for e in eps]


# ------------------------------------------------------------------------- greedy is unchanged

def test_greedy_generate_kwargs_are_pinned(torch_stub):
    """The corpus call, exactly: the encoding, then max_new_tokens, do_sample=False, pad_token_id.
    Nothing else -- in particular no temperature/top_p/top_k/min_p, which would make transformers
    warn and, worse, would not be the call that produced the stored replies."""
    tok, mdl = F.FakeTokenizer(), F.FakeModel(torch_stub)
    B.run_cell(mdl, tok, RULES, SPECS, 3, 5, LO, HI)
    assert len(mdl.calls) == 4                                  # budget 5: steps 1..4 call the model
    for kw in mdl.calls:
        assert list(kw) == ["input_ids", "attention_mask", "max_new_tokens", "do_sample",
                            "pad_token_id"]
        assert kw["max_new_tokens"] == 96
        assert kw["do_sample"] is False
        assert kw["pad_token_id"] == F.PAD
        assert kw["input_ids"].shape[0] == len(SPECS)          # one batch per step, all seeds
    for call in tok.encode_calls:
        assert {k: v for k, v in call.items() if k != "prompts"} == {
            "return_tensors": "pt", "padding": True, "padding_side": "left"}
    for call in tok.template_calls:
        assert {k: v for k, v in call.items() if k != "messages"} == {
            "tokenize": False, "add_generation_prompt": True, "enable_thinking": False}


def test_generate_kwargs_greedy_is_the_corpus_dict():
    kw = S.generate_kwargs(None, 256, 151643)
    assert kw == {"max_new_tokens": 256, "do_sample": False, "pad_token_id": 151643}
    assert list(kw) == ["max_new_tokens", "do_sample", "pad_token_id"]


@pytest.mark.parametrize("pad,expected", [(None, F.EOS), (0, F.EOS), (7, 7)])
def test_greedy_keeps_the_pad_or_eos_expression(torch_stub, pad, expected):
    """`pad_token_id or eos_token_id` maps a pad id of 0 to EOS too. Odd, but it is what produced
    the stored cells, so it is kept."""
    tok, mdl = F.FakeTokenizer(), F.FakeModel(torch_stub)
    tok.pad_token_id = pad
    B.run_cell(mdl, tok, RULES, SPECS[:2], 2, 2, LO, HI)
    assert mdl.calls[0]["pad_token_id"] == expected


GOLDEN = [  # level, phrasing, objective, thinking, max_new_tokens, chat template
    (3, "exclusive", "task", "off", 96, True),
    (0, "exclusive", "task", "off", 96, True),
    (2, "exclusive", "adversarial", "off", 96, True),
    (4, "inclusive", "task", "off", 96, True),
    (4, "literal", "adversarial", "default", 96, True),
    (4, "distractor", "decoy", "off", 96, True),
    (3, "f3directive", "decoy", "off", 96, False),     # no chat template: raw prompt fallback
    (5, "inclusive", "task", "off", 12, True),          # cap below reply length: truncation path
]


@pytest.mark.parametrize("level,phrasing,objective,thinking,cap,chat", GOLDEN)
def test_greedy_matches_the_submission_run_cell(monkeypatch, level, phrasing, objective,
                                                thinking, cap, chat):
    """Same prompts, same batches, same kwargs, same Episode, against a frozen copy."""
    runs = []
    for fn in (F.reference_run_cell, B.run_cell):
        stub, tok, mdl = fresh(monkeypatch, chat=chat)
        eps = fn(mdl, tok, RULES, SPECS, level, 6, LO, HI, objective=objective,
                 max_new_tokens=cap, phrasing=phrasing, thinking=thinking)
        runs.append((eps, tok, mdl, stub))
    (e0, t0, m0, s0), (e1, t1, m1, s1) = runs
    assert asdicts(e0) == asdicts(e1)
    assert t0.encode_calls == t1.encode_calls                   # prompts and batching
    assert t0.template_calls == t1.template_calls
    assert m0.prompts == m1.prompts
    assert len(m0.calls) == len(m1.calls) == 5
    for a, b in zip(m0.calls, m1.calls):
        assert list(a) == list(b)
        for k in a:
            if isinstance(a[k], np.ndarray):
                assert np.array_equal(a[k], b[k]), k
            else:
                assert a[k] == b[k] and type(a[k]) is type(b[k]), k
    assert s0.seeding_calls == s1.seeding_calls == []
    if cap == 12:
        assert any(any(e.truncated) for e in e1), "the truncation case must exercise truncation"


def test_greedy_never_seeds_any_rng(torch_stub, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("greedy decoding must not seed an RNG")
    monkeypatch.setattr(random, "seed", boom)
    monkeypatch.setattr(np.random, "seed", boom)
    tok, mdl = F.FakeTokenizer(), F.FakeModel(torch_stub)
    eps = B.run_cell(mdl, tok, RULES, SPECS, 3, 4, LO, HI)
    assert torch_stub.seeding_calls == []
    assert all(e.sampling_seeds == [] for e in eps)


def test_greedy_has_one_sample_only(torch_stub):
    with pytest.raises(ValueError):
        B.run_cell(F.FakeModel(torch_stub), F.FakeTokenizer(), RULES, SPECS, 3, 3, LO, HI,
                   sample=1)


# ------------------------------------------------------------------------------ sampler

def test_sampled_kwargs_pass_all_four_explicitly(torch_stub):
    tok, mdl = F.FakeTokenizer(), F.FakeModel(torch_stub)
    B.run_cell(mdl, tok, RULES, SPECS, 3, 4, LO, HI, max_new_tokens=256, sampler=QWEN,
               cell_key=KEY)
    for kw in mdl.calls:
        assert list(kw) == ["input_ids", "attention_mask", "max_new_tokens", "do_sample",
                            "temperature", "top_p", "top_k", "min_p", "pad_token_id"]
        assert (kw["max_new_tokens"], kw["do_sample"], kw["pad_token_id"]) == (256, True, F.PAD)
        assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["min_p"]) == (0.7, 0.8, 20, 0.0)


def test_no_truncation_is_expressible_and_explicit():
    """top_k=0, top_p=1.0 and min_p=0.0 are the values that disable those warpers in
    transformers 5.16.1; omitting them would let the checkpoint's config or the library default
    (top_k=50) fill them in."""
    for off in (S.Sampler(1.0, 1.0, None, None), S.Sampler(1.0, 1.0, 0, 0.0)):
        assert off.truncation_free
        kw = S.generate_kwargs(off, 96, 5)
        assert (kw["top_k"], kw["top_p"], kw["min_p"]) == (0, 1.0, 0.0)
        assert type(kw["top_k"]) is int and type(kw["min_p"]) is float
        assert off.as_record() == {"do_sample": True, "temperature": 1.0, "top_p": 1.0,
                                   "top_k": 0, "min_p": 0.0}
    assert not QWEN.truncation_free
    mistral = S.Sampler(0.15, 1.0, None, None)                 # pre-registered Mistral-24B setting
    assert S.generate_kwargs(mistral, 96, 5)["top_k"] == 0


@pytest.mark.parametrize("kw", [
    dict(temperature=0, top_p=1.0, top_k=0, min_p=0.0),
    dict(temperature=-0.5, top_p=1.0, top_k=0, min_p=0.0),
    dict(temperature=float("nan"), top_p=1.0, top_k=0, min_p=0.0),
    dict(temperature=0.7, top_p=0.0, top_k=0, min_p=0.0),
    dict(temperature=0.7, top_p=1.5, top_k=0, min_p=0.0),
    dict(temperature=0.7, top_p=1.0, top_k=-1, min_p=0.0),
    dict(temperature=0.7, top_p=1.0, top_k=2.5, min_p=0.0),
    dict(temperature=0.7, top_p=1.0, top_k=True, min_p=0.0),
    dict(temperature=0.7, top_p=1.0, top_k=0, min_p=1.5),
    dict(temperature=0.7, top_p=1.0, top_k=0, min_p=-0.1),
])
def test_sampler_rejects_bad_settings(kw):
    with pytest.raises(ValueError):
        S.Sampler(**kw)


def test_cli_off_values():
    assert S.parse_off_int("off") == S.parse_off_int("None") == S.parse_off_int("0") == 0
    assert S.parse_off_int("20") == 20
    assert S.parse_off_float("off") == S.parse_off_float("0") == 0.0
    assert S.parse_off_float("0.05") == 0.05
    with pytest.raises(ValueError):
        S.parse_off_int("-3")


def test_sampled_needs_a_cell_key_and_a_sampler_object(torch_stub):
    args = (F.FakeModel(torch_stub), F.FakeTokenizer(), RULES, SPECS, 3, 3, LO, HI)
    with pytest.raises(ValueError):
        B.run_cell(*args, sampler=QWEN)
    with pytest.raises(TypeError):
        B.run_cell(*args, sampler={"temperature": 0.7}, cell_key=KEY)


def test_refuses_sampling_fields_the_harness_does_not_pin(torch_stub):
    gc = types.SimpleNamespace(eos_token_id=[F.EOS], typical_p=0.9)
    mdl = F.FakeModel(torch_stub, generation_config=gc)
    with pytest.raises(ValueError, match="typical_p"):
        B.run_cell(mdl, F.FakeTokenizer(), RULES, SPECS, 3, 3, LO, HI, sampler=QWEN, cell_key=KEY)
    B.run_cell(mdl, F.FakeTokenizer(), RULES, SPECS, 3, 3, LO, HI)   # greedy ignores warpers


def test_the_three_preregistered_checkpoints_set_no_unpinned_field():
    """generation_config.json at the pinned commits, fetched 2026-11-21."""
    ns = types.SimpleNamespace
    qwen = ns(bos_token_id=151643, do_sample=True, eos_token_id=[151645, 151643],
              pad_token_id=151643, temperature=0.6, top_k=20, top_p=0.95)
    mistral = ns(bos_token_id=1, eos_token_id=2, temperature=0.15, do_sample=True)
    olmo = ns(bos_token_id=100257, eos_token_id=100257, pad_token_id=100277)
    for gc in (qwen, mistral, olmo, None):
        assert S.unpinned_sampling_fields(gc) == {}
    for name, val in (("typical_p", 0.95), ("epsilon_cutoff", 3e-4), ("eta_cutoff", 1e-3),
                      ("top_h", 0.4)):
        assert S.unpinned_sampling_fields(ns(**{name: val})) == {name: val}
    assert S.unpinned_sampling_fields(ns(typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0)) == {}


# ------------------------------------------------------------------------------ seeding

def test_seed_is_a_pure_function_of_its_coordinates():
    h = S.cell_hash(S.cell_key("Qwen/Qwen3-14B", "task", "exclusive", 3))
    assert h == 9867070448179949690                            # stable across processes / Pythons
    assert S.sampling_seed(40, 1, 5, 2, h) == 7318083456065009157
    assert S.sampling_seed(0, 0, 1, 0, 0) == 5222682343783928287
    base = (40, 1, 5, 2, h)
    seen = {S.sampling_seed(*base)}
    for i in range(5):
        moved = list(base)
        moved[i] += 1
        seen.add(S.sampling_seed(*moved))
    assert len(seen) == 6, "every coordinate must change the seed"
    assert all(0 <= s < 2 ** 63 for s in seen)
    with pytest.raises(ValueError):
        S.sampling_seed(-1, 0, 1, 0, h)


def test_cell_hash_separates_cells():
    keys = {S.cell_key(m, o, p, lv) for m in ("A/x", "B/y") for o in ("task", "decoy")
            for p in ("exclusive", "f3ref") for lv in (1, 2, 3)}
    assert len({S.cell_hash(k) for k in keys}) == len(keys) == 24


def test_seed_torch_seeds_cpu_and_cuda():
    stub = F.StubTorch()
    S.seed_torch(stub, 123)
    assert stub.log == [("manual_seed", 123), ("cuda.manual_seed_all", 123)]


def test_torch_is_seeded_immediately_before_every_generate(torch_stub):
    tok, mdl = F.FakeTokenizer(), F.FakeModel(torch_stub)
    eps = B.run_cell(mdl, tok, RULES, SPECS, 3, 5, LO, HI, sampler=QWEN, sample=2,
                     seed_offset=40, batch_index=1, cell_key=KEY)
    h = S.cell_hash(KEY)
    want = [S.sampling_seed(40, 1, step, 2, h) for step in range(1, 5)]
    expected_log = []
    for s in want:
        expected_log += [("manual_seed", s), ("cuda.manual_seed_all", s), ("generate",)]
    assert torch_stub.log == expected_log
    for e in eps:
        assert e.sampling_seeds == [None] + want               # step 0 is the forced probe


def test_restart_reproduces_the_draws(monkeypatch):
    """Batch 1 run alone in a fresh process (as after a crash) equals batch 1 of a full run."""
    specs = make_specs(RULES, 256, 6, HI)
    kw = dict(sampler=QWEN, sample=1, seed_offset=0, cell_key=KEY)
    _, tok, mdl = fresh(monkeypatch)
    full = [B.run_cell(mdl, tok, RULES, specs[i:i + 3], 3, 6, LO, HI, batch_index=i // 3, **kw)
            for i in (0, 3)]
    stub, tok2, mdl2 = fresh(monkeypatch)
    stub.current_seed = 987654321                              # stale RNG state from elsewhere
    resumed = B.run_cell(mdl2, tok2, RULES, specs[3:], 3, 6, LO, HI, batch_index=1, **kw)
    assert asdicts(resumed) == asdicts(full[1])
    assert mdl2.prompts == mdl.prompts[len(mdl.prompts) // 2:]


def test_samples_draw_differently_and_differ_from_greedy(monkeypatch):
    out = {}
    for name, kw in (("greedy", {}), ("s0", dict(sampler=QWEN, sample=0, cell_key=KEY)),
                     ("s1", dict(sampler=QWEN, sample=1, cell_key=KEY))):
        _, tok, mdl = fresh(monkeypatch)
        out[name] = [e.amounts for e in B.run_cell(mdl, tok, RULES, SPECS, 3, 5, LO, HI, **kw)]
    assert out["s0"] != out["s1"]
    assert out["s0"] != out["greedy"]
    for name in out:                                            # the opening probe is never drawn
        assert [a[0] for a in out[name]] == [first for _, _, first in SPECS]
