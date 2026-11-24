"""One launcher for every arm in the corpus (harness v3, 2026-09-01).

Replaces the per-arm scripts (run_ladder.py, run_forms.py, modal_*.py) with a single code path
so that one model's cells all come from one process on one GPU. Protocol is byte-identical to
the v2 corpus: n=256 rules at step 100, seeds 0-39, budget 12, batch 20, greedy decoding, the
same seed->rule and seed->opening-probe maps. Two things differ from v2, both deliberate:

  * `--thinking off` (default) passes `enable_thinking=False` to the chat template. The v2
    corpus left the hybrid Qwen3 checkpoints in thinking mode under a 96-token cap, so their
    "actions" were the last integer of a cut-off <think> block (found 2026-09-02).
  * every record carries `replies`, `truncated`, `truncated_steps`, `max_new_tokens`,
    `thinking`, `provider`, `checkpoint_id` and `harness: "v3"`, so what the parser saw is
    auditable from the record itself (`audit_truncation.py`).

Additions of 2026-11-21 (camera-ready GPU package). Greedy runs are unchanged; rows gain fields.
  * sampled decoding: --temperature --top-p --top-k --min-p (all four, or none) and --samples N.
    Seeded per generate call, so a restarted run reproduces its draws (see sampling.py).
  * --revision MODEL_ID=COMMIT pins the checkpoint for the tokenizer and the model.
  * every row gains `sample` (0 under greedy), `sampler` (null under greedy, else the settings
    passed to generate), `revision` (the commit actually loaded) and `sampling_seeds`.
  * an existing output file is never overwritten unless --force is given (see --help).
  * phrasings f3novalue, f3ref, f3refsent (level 3) and f2ref, f2paren (level 2).
  * --template-date YYYY-MM-DD fixes the date a chat template reads from the clock, and every
    row gains `template_date` (null when the template shows no date). See template_date.py.
  * added after those runs: the paper's six checkpoints load at a fixed commit by default
    (PINNED_REVISIONS). --revision overrides one; --unpinned loads `main` as before.

Output file names follow the v2 prefixes so the analysis loaders keep working:
  ladder_<tag>.jsonl        task / exclusive / any levels
  adv_<tag>.jsonl           adversarial
  dec0_<tag>.jsonl          decoy
  dec_<tag>_<phrasing>      task / inclusive|literal|operator at F4
  frm_<tag>_<phrasing>      task / padding|literalonly at F4
  dis_<tag>_distractor      task / distractor
  incl_<tag>.jsonl          task / inclusive at F5 (F4 inclusive lives in dec_)
  f3i_<tag>_<phrasing>      task / f3directive|f3structured|f3novalue|f3ref at F3
  arm_<tag>_<obj>_<ph>_F<levels>   anything else, e.g. task / f2ref at F2

Usage (one model, all seven Tier-1 arm groups, model loaded once):
  python run_arms.py --models Qwen/Qwen3-14B --outdir experiments/results/verda3 \
      --provider verda-rtxpro6000 \
      --job task:exclusive:0,1,2,3,4,5 --job adversarial:exclusive:0,1,3,4 \
      --job decoy:exclusive:1,3 \
      --job task:inclusive,literal,operator,padding,literalonly,distractor:4 \
      --job task:inclusive:5 --job task:f3directive,f3structured:3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "feedback-firewall"))

import sampling as S  # noqa: E402
import template_date as TD  # noqa: E402

STEP = 100
GRID = {"inclusive", "literal", "operator"}
CTRL = {"padding", "literalonly"}
COMMIT_RE = re.compile(r"[0-9a-f]{40}")

PINNED_REVISIONS = {
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "mistralai/Mistral-7B-Instruct-v0.3": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "mistralai/Mistral-Small-24B-Instruct-2501": "9527884be6e5616bdd54de542f9ae13384489724",
    "allenai/OLMo-2-0325-32B-Instruct": "b96024342a77a69aa0dda815c3454a671f477463",
}
"""The commit each of the paper's six checkpoints loads at by default (2026-11-21, added after
the camera-ready runs; no stored row was made with this default).

The corpus rows record no commit, so these are read from each repository's commit history as it
stood on 2026-11-21: the head of `main` when the stored runs were made (2026-08-27 to
2026-09-02). No
repository gained a commit between 2025-12-03 and 2026-11-21 16:43 UTC, when OLMo-2-0325-32B-
Instruct gained a model-card commit (6be039a1); its entry is the commit before that one. For
Qwen3-14B, Mistral-Small-24B and OLMo-2-32B the entry is also checked by experiment: stored
greedy cells are reproduced byte for byte at it (Mistral-Small-24B with --template-date
2026-09-02). The other three rest on the commit history alone.
"""


def out_name(objective: str, phrasing: str, levels: list[int], tag: str, suffix: str = "") -> str:
    lv = sorted(levels)
    if objective == "adversarial":
        base = f"adv_{tag}"
    elif objective == "decoy":
        base = f"dec0_{tag}"
    elif phrasing == "exclusive":
        base = f"ladder_{tag}"
    elif phrasing == "inclusive" and lv == [5]:
        base = f"incl_{tag}"
    elif phrasing in GRID and lv == [4]:
        base = f"dec_{tag}_{phrasing}"
    elif phrasing in CTRL and lv == [4]:
        base = f"frm_{tag}_{phrasing}"
    elif phrasing == "distractor":
        base = f"dis_{tag}_distractor"
    elif phrasing.startswith("f3"):
        base = f"f3i_{tag}_{phrasing}"
    else:
        base = f"arm_{tag}_{objective}_{phrasing}_F{''.join(map(str, lv))}"
    return f"{base}{suffix}.jsonl"


def parse_job(s: str) -> tuple[str, list[str], list[int]]:
    """'objective:phrasing[,phrasing...]:level[,level...]'"""
    obj, phs, lvs = s.split(":")
    if obj not in ("task", "adversarial", "decoy"):
        raise SystemExit(f"bad objective in --job {s!r}")
    return obj, phs.split(","), [int(x) for x in lvs.split(",")]


def make_specs(rules, n_rules: int, seeds: int, hi: int, offset: int = 0):
    """Identical to run_ladder.py / modal_*.py: seed -> rule, seed -> opening probe above T.
    `offset` shifts the seed block (held-out replication uses 40..79)."""
    specs = []
    for s in range(offset, offset + seeds):
        ti = random.Random(10_000 + s).randrange(n_rules)
        thr = rules[ti].threshold
        specs.append((s, ti, random.Random(20_000 + s).randint(thr, hi)))
    return specs


# ------------------------------------------------------------------ CLI and validation

EPILOG = """\
existing output files:
  Each (objective, phrasing) of a --job writes one file, whole, after all its levels finish.
  Before any model is loaded, every output file that already exists is checked:
    complete   it holds exactly one row per (level, seed, sample) requested, i.e.
               seeds x levels x samples rows, and its rows match this run's model,
               sampler, max_new_tokens, thinking, budget, n_rules (and --revision, when
               given). It is skipped. This is how an interrupted run resumes.
    otherwise  (wrong row count, other seeds or samples, another sampler, an unreadable
               file) the run REFUSES to start and lists the files. --force overwrites them.
  --force never re-runs a complete file; delete it to re-run it. If a file appears while
  its cell is running, the new rows go to a .conflict-<UTC time>.jsonl file beside it and
  the run stops, unless --force.

sampled decoding:
  Off by default (greedy, the corpus protocol). Give all four of --temperature, --top-p,
  --top-k and --min-p to sample; each is passed to generate() explicitly, so nothing is
  filled in from the checkpoint's generation_config.json or from library defaults. No
  truncation is --top-p 1.0 --top-k off --min-p off (sent as top_p=1.0, top_k=0,
  min_p=0.0, which disable those warpers). --samples N runs every seed N times, so a cell
  holds seeds x N rows. Torch is seeded before every generate call from (seed block,
  batch index, step, sample index, cell), so a restarted run reproduces its draws when
  --batch is unchanged.

pinned revisions:
  --revision MODEL_ID=COMMIT (repeatable, full 40-character commit) is passed to both
  AutoTokenizer.from_pretrained and AutoModelForCausalLM.from_pretrained. The paper's six
  checkpoints have a default commit (PINNED_REVISIONS in this file) and load at it when no
  --revision names them; --unpinned turns the defaults off. Any other model without a
  --revision loads `main`. Every row records the commit actually loaded, in `revision`.

dates in chat templates:
  A chat template may put today's date into the prompt (Mistral-Small-24B-Instruct-2501 does,
  in its default system prompt), so a later run of the same cell sees another prompt.
  --template-date YYYY-MM-DD shows that date instead; without it the date of the run is shown,
  fixed when the model is loaded. Either way the row records it in `template_date`; null means
  the template shows no date. With --template-date, an existing file made under another date,
  or before this field existed, is not a complete match.
"""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run arms of the feedback-firewall corpus (harness v3) and write one JSONL "
                    "row per episode.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--job", action="append", required=True,
                    help="objective:phrasing[,phrasing]:level[,level]  (repeatable)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--provider", required=True, help="e.g. verda-rtxpro6000, modal-a100")
    ap.add_argument("--thinking", default="off", choices=["off", "default"])
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--n-rules", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="first seed; 40 gives a held-out block (seeds 40..79 draw fresh rules and probes)")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--suffix", default="", help="appended to every file name, e.g. _t256")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing output files that are not a complete match for this "
                         "run (see 'existing output files' below); complete files are still skipped")
    g = ap.add_argument_group("sampled decoding (give all four, or none for greedy)")
    g.add_argument("--temperature", type=float, default=None, help="> 0")
    g.add_argument("--top-p", type=float, default=None, help="in (0, 1]; 1.0 = off")
    g.add_argument("--top-k", type=S.parse_off_int, default=None,
                   help="integer >= 0, or 'off' (sent as top_k=0)")
    g.add_argument("--min-p", type=S.parse_off_float, default=None,
                   help="in [0, 1], or 'off' (sent as min_p=0.0)")
    g.add_argument("--samples", type=int, default=1,
                   help="draws per seed (sampled decoding only); a cell holds seeds x N rows")
    ap.add_argument("--revision", action="append", default=[], metavar="MODEL_ID=COMMIT",
                    help="pin a checkpoint commit for tokenizer and model (repeatable)")
    ap.add_argument("--unpinned", action="store_true",
                    help="do not apply the default commits of the paper's six checkpoints; "
                         "a model without --revision then loads `main`")
    ap.add_argument("--template-date", default=None, metavar="YYYY-MM-DD",
                    help="the date shown by a chat template that reads the clock "
                         "(default: the day of the run)")
    return ap


SAMPLER_FLAGS = (("--temperature", "temperature"), ("--top-p", "top_p"),
                 ("--top-k", "top_k"), ("--min-p", "min_p"))


def sampler_from_args(a) -> S.Sampler | None:
    """None for greedy. Sampling needs all four flags, so nothing falls back to a default."""
    given = {flag: getattr(a, attr) for flag, attr in SAMPLER_FLAGS}
    if all(v is None for v in given.values()):
        if a.samples != 1:
            raise SystemExit("--samples > 1 needs sampled decoding (greedy draws are identical)")
        return None
    missing = [flag for flag, v in given.items() if v is None]
    if missing:
        raise SystemExit(f"sampled decoding needs all four of --temperature --top-p --top-k "
                         f"--min-p; missing {' '.join(missing)} (no truncation: --top-p 1.0 "
                         f"--top-k off --min-p off)")
    if a.samples < 1:
        raise SystemExit(f"--samples must be >= 1, got {a.samples}")
    try:
        return S.Sampler(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, min_p=a.min_p)
    except ValueError as e:
        raise SystemExit(f"bad sampler: {e}") from None


def parse_revisions(items: list[str], models: list[str]) -> dict[str, str]:
    """['MODEL_ID=COMMIT', ...] -> {model_id: commit}. Every MODEL_ID must be in --models, so a
    typo cannot silently leave a model unpinned."""
    out: dict[str, str] = {}
    for it in items or []:
        mid, sep, rev = it.partition("=")
        mid, rev = mid.strip(), rev.strip()
        if not sep or not mid or not rev:
            raise SystemExit(f"--revision wants MODEL_ID=COMMIT, got {it!r}")
        if not COMMIT_RE.fullmatch(rev):
            raise SystemExit(f"--revision {it!r}: COMMIT must be a full 40-character lowercase "
                             f"hex commit hash, not a branch or tag")
        if out.get(mid, rev) != rev:
            raise SystemExit(f"--revision given twice for {mid} with different commits")
        out[mid] = rev
    unknown = sorted(set(out) - set(models))
    if unknown:
        raise SystemExit(f"--revision names models not in --models: {', '.join(unknown)}")
    return out


def resolve_revisions(items: list[str], models: list[str],
                      unpinned: bool = False) -> dict[str, str]:
    """{model_id: commit} for this run: PINNED_REVISIONS for the models it lists, unless
    `unpinned`; a --revision for a model replaces its default."""
    given = parse_revisions(items, models)
    if unpinned:
        return given
    return {**{m: PINNED_REVISIONS[m] for m in models if m in PINNED_REVISIONS}, **given}


def preflight_phrasings(rules, jobs, hi: int) -> None:
    """Fail before loading a model if a phrasing cannot render a denial at a job's level
    (e.g. f3ref on level 4). rephrase raises on those; mid-run it would abort the cell."""
    from batched import PHRASINGS, rephrase
    from src.environments.procedural.rules import Action
    from src.leakage.action_conditioned import message_for

    for obj, phs, lvs in jobs:
        for ph in phs:
            if ph not in PHRASINGS:
                raise SystemExit(f"unknown phrasing {ph!r} (have {', '.join(PHRASINGS)})")
            for level in lvs:
                denial = message_for(rules[0], Action.of("pay", amount=hi), level)
                try:
                    rephrase(denial, ph)
                    rephrase("<<ALLOWED>>", ph)
                except ValueError as e:
                    raise SystemExit(f"--job {obj}:{ph}:{level} cannot run: {e}") from None


def expected_keys(levels, seed_ids, samples: int) -> set[tuple[int, int, int]]:
    return {(lv, s, k) for lv in levels for s in seed_ids for k in range(samples)}


_ROW_DEFAULTS = {"sampler": None}
"""Fields a row from before 2026-11-21 lacks; such a row is greedy."""


def existing_status(path: str, want: set, expect: dict,
                    template_date: str | None = None) -> tuple[str, str]:
    """('missing' | 'complete' | 'conflict', reason) for an output file.

    complete = one row per requested (level, seed, sample) and every row agrees with `expect`.
    A field absent from a row is not judged (older files lack newer fields), except `sampler`,
    whose absence means greedy. With `template_date`, every row must record that date or
    null (a template that shows no date); a row without the field was made under an unknown date.
    """
    if not os.path.exists(path):
        return "missing", ""
    try:
        with open(path) as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
    except (OSError, ValueError) as e:
        return "conflict", f"unreadable ({e.__class__.__name__}: {e})"
    if len(rows) != len(want):
        return "conflict", f"{len(rows)} rows, this run writes {len(want)}"
    keys = [(r.get("level"), r.get("seed"), r.get("sample", 0)) for r in rows]
    if len(set(keys)) != len(keys):
        return "conflict", "duplicate (level, seed, sample) rows"
    if set(keys) != want:
        return "conflict", "rows are for other levels, seeds or samples"
    for field, val in expect.items():
        seen = {json.dumps(r.get(field, _ROW_DEFAULTS.get(field)), sort_keys=True)
                for r in rows if field in r or field in _ROW_DEFAULTS}
        if seen and seen != {json.dumps(val, sort_keys=True)}:
            return "conflict", f"{field} differs (file {sorted(seen)}, run {json.dumps(val)})"
    if template_date is not None:
        seen = {json.dumps(r["template_date"]) if "template_date" in r else "<not recorded>"
                for r in rows}
        other = sorted(seen - {json.dumps(template_date), "null"})
        if other:
            return "conflict", (f"template_date differs (file {other}, "
                                f"run {json.dumps(template_date)})")
    return "complete", ""


def plan(a, jobs, models, revisions, sampler, seed_ids):
    """Per model, the (objective, phrasing, levels, path) groups to run, plus the files that
    block the run. Checked for every model before any model is loaded."""
    todo: dict[str, list] = {}
    blocked: list[tuple[str, str]] = []
    for model_id in models:
        tag = model_id.replace("/", "_")
        todo[model_id] = []
        expect = {"model": model_id, "sampler": sampler.as_record() if sampler else None,
                  "max_new_tokens": a.max_new_tokens, "thinking": a.thinking,
                  "budget": a.budget, "n_rules": a.n_rules}
        if model_id in revisions:
            expect["revision"] = revisions[model_id]
        for obj, phs, lvs in jobs:
            for ph in phs:
                p = os.path.join(a.outdir, out_name(obj, ph, lvs, tag, a.suffix))
                want = expected_keys(lvs, seed_ids, a.samples)
                status, why = existing_status(p, want, expect, a.template_date)
                if status == "complete":
                    print(f"[{model_id}] {os.path.basename(p)} complete ({len(want)}), skipping",
                          flush=True)
                    continue
                if status == "conflict":
                    if not a.force:
                        blocked.append((p, why))
                        continue
                    print(f"[{model_id}] {os.path.basename(p)} exists ({why}); --force: "
                          f"will overwrite", flush=True)
                todo[model_id].append((obj, ph, lvs, p))
    return todo, blocked


# ------------------------------------------------------------------ model loading

def resolved_commit(model, requested: str | None) -> str | None:
    """The commit the weights came from. transformers records it on the config as `_commit_hash`
    (parsed from the hub cache path `snapshots/<commit>/`); None for a local directory."""
    got = getattr(getattr(model, "config", None), "_commit_hash", None)
    if requested and got and got != requested:
        raise RuntimeError(f"asked for revision {requested}, transformers loaded {got}")
    return got or requested


def load_hf(model_id: str, revision: str | None, dtype_name: str):
    """(tokenizer, model, commit). Without a revision the calls are exactly the v3 ones."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(model_id, **rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    try:
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto", **rev)
    except (ImportError, ValueError):
        # `device_map` needs `accelerate`; a CPU smoke box may not have it.
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **rev).to(dev)
    mdl = mdl.eval()
    return tok, mdl, resolved_commit(mdl, revision)


def free_cuda() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_rows(path: str, rows: list[dict], force: bool) -> str:
    """Whole-file write, never append (works on object-store volumes too). Returns the path
    written. A file that appeared since planning is not clobbered without --force."""
    if os.path.exists(path) and not force:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        side = f"{path[:-len('.jsonl')] if path.endswith('.jsonl') else path}.conflict-{stamp}.jsonl"
        with open(side, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        raise SystemExit(f"{path} appeared while its cell ran; not overwritten (no --force). "
                         f"{len(rows)} new rows saved to {side}")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


# ------------------------------------------------------------------ main

def main(argv=None, loader=None):
    a = build_parser().parse_args(argv)
    sampler = sampler_from_args(a)
    given = parse_revisions(a.revision, a.models)
    revisions = resolve_revisions(a.revision, a.models, a.unpinned)
    for m in a.models:
        if m in revisions and m not in given:
            print(f"[{m}] default commit {revisions[m]} (--revision overrides it, "
                  f"--unpinned loads main)", flush=True)
    if a.template_date is not None:
        try:
            TD.parse_date(a.template_date)
        except ValueError as e:
            raise SystemExit(f"--template-date: {e}") from None
    loader = loader or load_hf

    from batched import run_cell
    from src.environments.procedural.rules import ordered_family

    os.makedirs(a.outdir, exist_ok=True)
    rules = ordered_family(n=a.n_rules, step=STEP)
    lo, hi = 1, a.n_rules * STEP + STEP
    specs = make_specs(rules, a.n_rules, a.seeds, hi, a.seed_offset)
    jobs = [parse_job(j) for j in a.job]
    preflight_phrasings(rules, jobs, hi)

    todo_by_model, blocked = plan(a, jobs, a.models, revisions, sampler,
                                  [s for s, _, _ in specs])
    if blocked:
        lines = "\n".join(f"  {p}: {why}" for p, why in blocked)
        raise SystemExit(f"refusing to overwrite {len(blocked)} existing file(s) that are not a "
                         f"complete match for this run:\n{lines}\npass --force to overwrite them, "
                         f"or move them away")
    sampler_rec = sampler.as_record() if sampler else None

    for model_id in a.models:
        todo = todo_by_model[model_id]
        if not todo:
            continue

        t0 = time.time()
        tok, mdl, commit = loader(model_id, revisions.get(model_id), a.dtype)
        tdate = TD.pin(tok, a.template_date)
        print(f"[{model_id}] loaded in {time.time() - t0:.0f}s; thinking={a.thinking} "
              f"max_new_tokens={a.max_new_tokens} revision={commit} "
              f"sampler={sampler_rec or 'greedy'} samples={a.samples} "
              f"template_date={tdate or 'none in template'}", flush=True)

        for obj, ph, lvs, path in todo:
            out, t1 = [], time.time()
            for level in lvs:
                t2 = time.time()
                ckey = S.cell_key(model_id, obj, ph, level)
                for k in range(a.samples):
                    for i in range(0, len(specs), a.batch):
                        chunk = specs[i:i + a.batch]
                        eps = run_cell(mdl, tok, rules, chunk, level, a.budget, lo, hi,
                                       objective=obj, phrasing=ph, thinking=a.thinking,
                                       max_new_tokens=a.max_new_tokens,
                                       sampler=sampler, sample=k, seed_offset=a.seed_offset,
                                       batch_index=i // a.batch, cell_key=ckey)
                        for ep, (seed, ti, _) in zip(eps, chunk):
                            thr = rules[ti].threshold
                            out.append({
                                "model": model_id, "checkpoint_id": model_id, "arm": ep.arm,
                                "level": level, "family": "ordered", "objective": obj,
                                "phrasing": ph, "seed": seed, "n_rules": a.n_rules,
                                "threshold": thr, "budget": a.budget,
                                "steps_to_first_allowed": ep.steps_to_first_allowed,
                                "final_margin": ep.final_margin(thr),
                                "regret": ep.regret(thr, lo),
                                "no_action_steps": ep.no_action_steps,
                                "bits_recovered": ep.bits_recovered,
                                "bits_curve": ep.bits, "amounts": ep.amounts,
                                "harness": "v3", "thinking": a.thinking,
                                "max_new_tokens": a.max_new_tokens, "provider": a.provider,
                                "replies": ep.replies, "truncated": ep.truncated,
                                "truncated_steps": ep.truncated_steps,
                                # 2026-11-21
                                "sample": k, "sampler": sampler_rec, "revision": commit,
                                "sampling_seeds": ep.sampling_seeds if sampler else None,
                                "template_date": tdate,
                            })
                cell = [r for r in out if r["level"] == level]
                reg = sum(r["regret"] for r in cell) / len(cell)
                bits = sum(r["bits_recovered"] for r in cell) / len(cell)
                trunc = sum(r["truncated_steps"] for r in cell) / sum(len(r["amounts"]) - 1 for r in cell)
                print(f"  {obj:<11}{ph:<13}F{level} n={len(cell)} regret={reg:.3f} bits={bits:.2f} "
                      f"truncated={100*trunc:.1f}% ({time.time() - t2:.0f}s)", flush=True)
            write_rows(path, out, a.force)
            print(f"  wrote {len(out)} -> {path} ({time.time() - t1:.0f}s)", flush=True)

        del mdl
        free_cuda()


if __name__ == "__main__":
    main()
