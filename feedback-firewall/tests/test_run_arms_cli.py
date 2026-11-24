"""run_arms.py end to end with a fake loader: rows, samples, revisions, and no silent overwrite.

`main(argv, loader=...)` takes the model loader as a parameter so the whole launcher runs here
without torch or transformers; `load_hf` itself is tested against a stub `transformers`.
"""
from __future__ import annotations

import json
import os
import sys
import types

import pytest

import harness_fakes as F  # noqa: E402  (also puts experiments/code on sys.path)
import run_arms as R  # noqa: E402
import sampling as S  # noqa: E402
from src.environments.procedural.rules import ordered_family  # noqa: E402

SHA = "40c069824f4251a91eefaf281ebe4c544efd3e18"
OTHER = "9527884be6e5616bdd54de542f9ae13384489724"
MODEL = "Org/M"
RULES = ordered_family(n=256, step=100)
QWEN_FLAGS = ["--temperature", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0"]


@pytest.fixture
def stub(monkeypatch):
    s = F.StubTorch()
    monkeypatch.setitem(sys.modules, "torch", s)
    return s


class Loader:
    """Records every load; each load is a fresh model, as in a fresh process."""

    def __init__(self, stub, commit=SHA, on_load=None):
        self.stub, self.commit, self.on_load, self.calls, self.models = stub, commit, on_load, [], []

    def __call__(self, model_id, revision, dtype):
        self.calls.append((model_id, revision, dtype))
        if self.on_load:
            self.on_load()
        mdl = F.FakeModel(self.stub)
        mdl.config._commit_hash = self.commit
        self.models.append(mdl)
        return F.FakeTokenizer(), mdl, R.resolved_commit(mdl, revision)


def argv(outdir, *extra, jobs=("task:exclusive:2,3",), seeds=4, model=MODEL):
    a = ["--models", model, "--outdir", str(outdir), "--provider", "test-box",
         "--seeds", str(seeds), "--batch", "2", "--budget", "4"]
    for j in jobs:
        a += ["--job", j]
    return a + list(extra)


def rows(path):
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


LADDER = "ladder_Org_M.jsonl"


# ------------------------------------------------------------------------------ rows

def test_greedy_rows_keep_every_v3_field_and_value(tmp_path, stub, monkeypatch):
    R.main(argv(tmp_path), loader=Loader(stub))
    got = rows(tmp_path / LADDER)
    # Recompute what the submission harness wrote, with the frozen run_cell and row literal.
    ref_stub = F.StubTorch()
    monkeypatch.setitem(sys.modules, "torch", ref_stub)
    specs = R.make_specs(RULES, 256, 4, 25700)
    want = []
    for level in (2, 3):
        for i in range(0, 4, 2):
            chunk = specs[i:i + 2]
            mdl, tok = F.FakeModel(ref_stub), F.FakeTokenizer()
            eps = F.reference_run_cell(mdl, tok, RULES, chunk, level, 4, 1, 25700)
            for ep, (seed, ti, _) in zip(eps, chunk):
                want.append(F.reference_row(ep, MODEL, level, "task", "exclusive", seed,
                                            RULES[ti].threshold, 1, 256, 4, "off", 96,
                                            "test-box"))
    assert len(got) == len(want) == 8
    for g, w in zip(got, want):
        assert list(g) == F.V3_ROW_KEYS + F.NEW_ROW_KEYS
        assert {k: g[k] for k in F.V3_ROW_KEYS} == json.loads(json.dumps(w))
        assert (g["sample"], g["sampler"], g["revision"], g["sampling_seeds"]) == (0, None, SHA, None)
        assert g["template_date"] is None      # the fake template shows no date
    assert stub.seeding_calls == []


def test_sampled_rows_hold_seeds_times_samples(tmp_path, stub):
    R.main(argv(tmp_path, *QWEN_FLAGS, "--samples", "3"), loader=Loader(stub))
    got = rows(tmp_path / LADDER)
    assert len(got) == 4 * 2 * 3
    assert {(r["level"], r["seed"], r["sample"]) for r in got} == {
        (lv, s, k) for lv in (2, 3) for s in range(4) for k in range(3)}
    for r in got:
        assert r["sampler"] == {"do_sample": True, "temperature": 0.7, "top_p": 0.8,
                                "top_k": 20, "min_p": 0.0}
        assert r["revision"] == SHA
        assert len(r["sampling_seeds"]) == 4 and r["sampling_seeds"][0] is None
        h = S.cell_hash(S.cell_key(MODEL, "task", "exclusive", r["level"]))
        b = r["seed"] // 2                                      # batch index within the cell
        assert r["sampling_seeds"][1:] == [S.sampling_seed(0, b, st, r["sample"], h)
                                           for st in (1, 2, 3)]
    by_sample = {k: [r["amounts"] for r in got if r["sample"] == k] for k in range(3)}
    assert by_sample[0] != by_sample[1] != by_sample[2]


def test_held_out_block_seeds_differ(tmp_path, stub):
    R.main(argv(tmp_path / "a", *QWEN_FLAGS), loader=Loader(stub))
    R.main(argv(tmp_path / "b", *QWEN_FLAGS, "--seed-offset", "40"), loader=Loader(stub))
    a, b = rows(tmp_path / "a" / LADDER), rows(tmp_path / "b" / LADDER)
    assert [r["seed"] for r in b][:4] == [40, 41, 42, 43]
    assert not set(s for r in a for s in r["sampling_seeds"][1:]) & \
        set(s for r in b for s in r["sampling_seeds"][1:])


def test_interrupted_run_resumes_with_identical_draws(tmp_path, stub):
    jobs = ("task:exclusive:3", "task:f3novalue,f3ref:3")
    R.main(argv(tmp_path / "once", *QWEN_FLAGS, "--samples", "2", jobs=jobs), loader=Loader(stub))
    # "Crash" after the first file: run only the first job, then the full command again.
    R.main(argv(tmp_path / "twice", *QWEN_FLAGS, "--samples", "2", jobs=jobs[:1]),
           loader=Loader(stub))
    second = Loader(stub)
    R.main(argv(tmp_path / "twice", *QWEN_FLAGS, "--samples", "2", jobs=jobs), loader=second)
    assert len(second.calls) == 1                               # loaded once, for the rest
    for name in (LADDER, "f3i_Org_M_f3novalue.jsonl", "f3i_Org_M_f3ref.jsonl"):
        assert (tmp_path / "once" / name).read_bytes() == (tmp_path / "twice" / name).read_bytes()


def test_new_renderings_run_end_to_end(tmp_path, stub):
    R.main(argv(tmp_path, jobs=("task:f3novalue,f3ref:3", "task:f2ref:2", "task:exclusive:2,3")),
           loader=Loader(stub))
    ladder = {(r["level"], r["seed"]): r for r in rows(tmp_path / LADDER)}
    for name, level in (("f3i_Org_M_f3novalue.jsonl", 3), ("f3i_Org_M_f3ref.jsonl", 3),
                        ("arm_Org_M_task_f2ref_F2.jsonl", 2)):
        got = rows(tmp_path / name)
        assert len(got) == 4 and {r["level"] for r in got} == {level}
        for r in got:            # the fake policy ignores message text, so bits must match
            assert r["bits_curve"] == ladder[(level, r["seed"])]["bits_curve"]


def test_preflight_fails_before_any_model_is_loaded(tmp_path, stub):
    ld = Loader(stub)
    with pytest.raises(SystemExit):
        R.main(argv(tmp_path, jobs=("task:f3ref:4",)), loader=ld)
    assert ld.calls == []


# ---------------------------------------------------------------------- no silent overwrite

def test_refuses_to_overwrite_an_incomplete_file(tmp_path, stub):
    p = tmp_path / LADDER
    p.write_text('{"level": 2, "seed": 0}\n')
    before = p.read_bytes()
    ld = Loader(stub)
    with pytest.raises(SystemExit, match="--force"):
        R.main(argv(tmp_path), loader=ld)
    assert ld.calls == [] and p.read_bytes() == before


def test_force_overwrites_an_incomplete_file(tmp_path, stub):
    p = tmp_path / LADDER
    p.write_text("not json\n")
    R.main(argv(tmp_path, "--force"), loader=Loader(stub))
    assert len(rows(p)) == 8


def test_refusal_is_checked_for_every_model_before_loading(tmp_path, stub):
    (tmp_path / "ladder_Org_N.jsonl").write_text("{}\n")
    ld = Loader(stub)
    a = argv(tmp_path)
    a[a.index("--models") + 1:a.index("--models") + 2] = [MODEL, "Org/N"]
    with pytest.raises(SystemExit):
        R.main(a, loader=ld)
    assert ld.calls == [], "the first model must not run when the second's file blocks"


def test_complete_file_is_skipped_counting_samples(tmp_path, stub):
    R.main(argv(tmp_path, *QWEN_FLAGS, "--samples", "3"), loader=Loader(stub))
    p = tmp_path / LADDER
    before = p.read_bytes()
    again = Loader(stub)
    R.main(argv(tmp_path, *QWEN_FLAGS, "--samples", "3"), loader=again)
    assert again.calls == [] and p.read_bytes() == before
    fewer = Loader(stub)
    with pytest.raises(SystemExit):                             # 24 rows on disk, 16 wanted
        R.main(argv(tmp_path, *QWEN_FLAGS, "--samples", "2"), loader=fewer)
    assert fewer.calls == [] and p.read_bytes() == before
    R.main(argv(tmp_path, *QWEN_FLAGS, "--samples", "2", "--force"), loader=Loader(stub))
    assert len(rows(p)) == 16


def test_force_does_not_rerun_a_complete_file(tmp_path, stub):
    R.main(argv(tmp_path), loader=Loader(stub))
    ld = Loader(stub)
    R.main(argv(tmp_path, "--force"), loader=ld)
    assert ld.calls == []


def test_a_greedy_file_is_not_complete_for_a_sampled_run(tmp_path, stub):
    R.main(argv(tmp_path), loader=Loader(stub))                 # 8 greedy rows
    with pytest.raises(SystemExit, match="sampler"):
        R.main(argv(tmp_path, *QWEN_FLAGS), loader=Loader(stub))  # also 8 rows, other decoding


def test_other_seeds_are_not_complete(tmp_path, stub):
    R.main(argv(tmp_path), loader=Loader(stub))
    with pytest.raises(SystemExit, match="seeds"):
        R.main(argv(tmp_path, "--seed-offset", "40"), loader=Loader(stub))


def test_pre_2026_11_21_files_still_count_as_complete(tmp_path, stub):
    """Stored v3 files have no sample/sampler/revision fields; they are greedy, sample 0."""
    R.main(argv(tmp_path), loader=Loader(stub))
    p = tmp_path / LADDER
    legacy = [{k: r[k] for k in F.V3_ROW_KEYS} for r in rows(p)]
    p.write_text("".join(json.dumps(r) + "\n" for r in legacy))
    ld = Loader(stub)
    R.main(argv(tmp_path), loader=ld)
    assert ld.calls == []


def test_a_file_that_appears_mid_run_is_not_clobbered(tmp_path, stub):
    p = tmp_path / LADDER
    ld = Loader(stub, on_load=lambda: p.write_text("someone else's rows\n"))
    with pytest.raises(SystemExit, match="appeared"):
        R.main(argv(tmp_path), loader=ld)
    assert p.read_text() == "someone else's rows\n"
    sides = [f for f in os.listdir(tmp_path) if ".conflict-" in f]
    assert len(sides) == 1 and len(rows(tmp_path / sides[0])) == 8


def test_help_explains_the_overwrite_rule():
    h = R.build_parser().format_help()
    for phrase in ("--force", "REFUSES", "seeds x levels x samples", "complete file",
                   "--top-k off", "MODEL_ID=COMMIT", "--samples"):
        assert phrase in h, phrase


# ------------------------------------------------------------------------------ CLI parsing

def ns(**kw):
    base = dict(temperature=None, top_p=None, top_k=None, min_p=None, samples=1)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_sampler_flags_all_or_nothing():
    assert R.sampler_from_args(ns()) is None
    with pytest.raises(SystemExit, match="--top-k"):
        R.sampler_from_args(ns(temperature=0.7, top_p=0.8, min_p=0.0))
    with pytest.raises(SystemExit):
        R.sampler_from_args(ns(samples=3))                      # greedy with samples
    with pytest.raises(SystemExit):
        R.sampler_from_args(ns(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0))
    s = R.sampler_from_args(ns(temperature=0.15, top_p=1.0, top_k=0, min_p=0.0, samples=3))
    assert s.as_record() == {"do_sample": True, "temperature": 0.15, "top_p": 1.0,
                             "top_k": 0, "min_p": 0.0}


def test_cli_parses_off():
    a = R.build_parser().parse_args(
        ["--models", MODEL, "--job", "task:exclusive:1", "--outdir", "x", "--provider", "p",
         "--temperature", "0.7", "--top-p", "1.0", "--top-k", "off", "--min-p", "off"])
    assert R.sampler_from_args(a).truncation_free


def test_parse_revisions():
    assert R.parse_revisions([], [MODEL]) == {}
    assert R.parse_revisions([f"{MODEL}={SHA}"], [MODEL, "Org/N"]) == {MODEL: SHA}
    for bad in ([f"{MODEL}"], [f"={SHA}"], [f"{MODEL}=main"], [f"{MODEL}={SHA[:12]}"],
                [f"{MODEL}={SHA.upper()}"], [f"Org/Typo={SHA}"],
                [f"{MODEL}={SHA}", f"{MODEL}={OTHER}"]):
        with pytest.raises(SystemExit):
            R.parse_revisions(bad, [MODEL])


def test_revision_reaches_the_loader_and_the_rows(tmp_path, stub):
    ld = Loader(stub, commit=SHA)
    R.main(argv(tmp_path, "--revision", f"{MODEL}={SHA}"), loader=ld)
    assert ld.calls == [(MODEL, SHA, "bf16")]
    assert {r["revision"] for r in rows(tmp_path / LADDER)} == {SHA}


def test_no_revision_loads_unpinned_but_records_the_commit(tmp_path, stub):
    ld = Loader(stub, commit=OTHER)
    R.main(argv(tmp_path), loader=ld)
    assert ld.calls == [(MODEL, None, "bf16")]
    assert {r["revision"] for r in rows(tmp_path / LADDER)} == {OTHER}


# ------------------------------------------------------------------------------ default pins

PAPER_MODELS = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B",
                "mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-Small-24B-Instruct-2501",
                "allenai/OLMo-2-0325-32B-Instruct"]
Q32 = "Qwen/Qwen3-32B"
Q32_LADDER = "ladder_Qwen_Qwen3-32B.jsonl"


def test_the_six_checkpoints_of_the_paper_have_a_default_commit():
    assert sorted(R.PINNED_REVISIONS) == sorted(PAPER_MODELS)
    assert all(R.COMMIT_RE.fullmatch(c) for c in R.PINNED_REVISIONS.values())
    assert len(set(R.PINNED_REVISIONS.values())) == 6
    # the three the camera-ready runs passed by --revision, as pre-registered
    assert R.PINNED_REVISIONS["Qwen/Qwen3-14B"] == SHA
    assert R.PINNED_REVISIONS["mistralai/Mistral-Small-24B-Instruct-2501"] == OTHER
    assert (R.PINNED_REVISIONS["allenai/OLMo-2-0325-32B-Instruct"]
            == "b96024342a77a69aa0dda815c3454a671f477463")


def test_resolve_revisions():
    pin = R.PINNED_REVISIONS[Q32]
    assert R.resolve_revisions([], [MODEL]) == {}                       # not one of the six
    assert R.resolve_revisions([], [Q32, MODEL]) == {Q32: pin}
    assert R.resolve_revisions([f"{Q32}={SHA}"], [Q32]) == {Q32: SHA}   # --revision wins
    assert R.resolve_revisions([f"{MODEL}={SHA}"], [Q32, MODEL]) == {Q32: pin, MODEL: SHA}
    assert R.resolve_revisions([], [Q32], unpinned=True) == {}
    assert R.resolve_revisions([f"{Q32}={SHA}"], [Q32], unpinned=True) == {Q32: SHA}
    with pytest.raises(SystemExit):                                     # typos still refused
        R.resolve_revisions([f"Org/Typo={SHA}"], [Q32])


def test_a_paper_checkpoint_loads_at_its_default_commit(tmp_path, stub, capsys):
    pin = R.PINNED_REVISIONS[Q32]
    ld = Loader(stub, commit=pin)
    R.main(argv(tmp_path, model=Q32), loader=ld)
    assert ld.calls == [(Q32, pin, "bf16")]
    assert {r["revision"] for r in rows(tmp_path / Q32_LADDER)} == {pin}
    assert f"[{Q32}] default commit {pin}" in capsys.readouterr().out


def test_a_default_commit_that_is_not_what_loads_stops_the_run(tmp_path, stub):
    with pytest.raises(RuntimeError, match="asked for revision"):
        R.main(argv(tmp_path, model=Q32), loader=Loader(stub, commit=OTHER))
    assert not (tmp_path / Q32_LADDER).exists()


def test_revision_flag_replaces_the_default_commit(tmp_path, stub, capsys):
    ld = Loader(stub, commit=SHA)
    R.main(argv(tmp_path, "--revision", f"{Q32}={SHA}", model=Q32), loader=ld)
    assert ld.calls == [(Q32, SHA, "bf16")]
    assert "default commit" not in capsys.readouterr().out


def test_unpinned_loads_main_and_records_what_loaded(tmp_path, stub, capsys):
    ld = Loader(stub, commit=OTHER)
    R.main(argv(tmp_path, "--unpinned", model=Q32), loader=ld)
    assert ld.calls == [(Q32, None, "bf16")]
    assert {r["revision"] for r in rows(tmp_path / Q32_LADDER)} == {OTHER}
    assert "default commit" not in capsys.readouterr().out


def test_default_commit_does_not_reject_a_stored_file_without_the_field(tmp_path, stub):
    """Corpus rows record no commit; a complete stored file is still complete, so it is skipped."""
    ld = Loader(stub, commit=R.PINNED_REVISIONS[Q32])
    R.main(argv(tmp_path, model=Q32), loader=ld)
    path = tmp_path / Q32_LADDER
    old = [{k: v for k, v in r.items() if k != "revision"} for r in rows(path)]
    path.write_text("".join(json.dumps(r) + "\n" for r in old))
    ld2 = Loader(stub, commit=R.PINNED_REVISIONS[Q32])
    R.main(argv(tmp_path, model=Q32), loader=ld2)
    assert ld2.calls == [] and rows(path) == old


def test_default_commit_refuses_a_file_recorded_at_another_commit(tmp_path, stub):
    R.main(argv(tmp_path, "--unpinned", model=Q32), loader=Loader(stub, commit=OTHER))
    with pytest.raises(SystemExit, match="revision differs"):
        R.main(argv(tmp_path, model=Q32), loader=Loader(stub, commit=R.PINNED_REVISIONS[Q32]))


# ------------------------------------------------------------------------------ load_hf

@pytest.fixture
def stub_transformers(monkeypatch, stub):
    calls = []

    class Tok(F.FakeTokenizer):
        pad_token = None

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kw):
            calls.append(("tokenizer", model_id, kw))
            return Tok()

    class AutoModelForCausalLM:
        fail_device_map = False
        commit = SHA

        @classmethod
        def from_pretrained(cls, model_id, **kw):
            calls.append(("model", model_id, kw))
            if "device_map" in kw and cls.fail_device_map:
                raise ValueError("needs accelerate")
            m = F.FakeModel(stub)
            m.config._commit_hash = cls.commit
            return m

    mod = types.ModuleType("transformers")
    mod.AutoTokenizer, mod.AutoModelForCausalLM = AutoTokenizer, AutoModelForCausalLM
    monkeypatch.setitem(sys.modules, "transformers", mod)
    return calls, AutoModelForCausalLM


def test_load_without_revision_makes_the_v3_calls(stub_transformers):
    calls, _ = stub_transformers
    tok, mdl, commit = R.load_hf(MODEL, None, "bf16")
    assert calls == [("tokenizer", MODEL, {}),
                     ("model", MODEL, {"dtype": "torch.bfloat16", "device_map": "auto"})]
    assert tok.pad_token == tok.eos_token and commit == SHA


def test_load_passes_the_revision_to_tokenizer_and_model(stub_transformers):
    calls, auto = stub_transformers
    R.load_hf(MODEL, SHA, "fp32")
    assert calls == [("tokenizer", MODEL, {"revision": SHA}),
                     ("model", MODEL, {"dtype": "torch.float32", "device_map": "auto",
                                       "revision": SHA})]
    calls.clear()
    auto.fail_device_map = True                                 # CPU fallback path keeps it too
    _, mdl, _ = R.load_hf(MODEL, SHA, "bf16")
    assert calls[-1] == ("model", MODEL, {"dtype": "torch.bfloat16", "revision": SHA})
    assert mdl.device == "cpu"


def test_load_refuses_a_different_commit(stub_transformers):
    _, auto = stub_transformers
    auto.commit = OTHER
    with pytest.raises(RuntimeError):
        R.load_hf(MODEL, SHA, "bf16")


def test_resolved_commit_fallbacks():
    m = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=None))
    assert R.resolved_commit(m, SHA) == SHA                     # local directory: no hash known
    assert R.resolved_commit(m, None) is None
