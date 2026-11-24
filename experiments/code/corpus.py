"""The one place that knows where the episode records live and which ones count.

Every analysis script (final_sweep, make_tables, figures, analyze_f3iso, audit_truncation,
scripts/verify_submission) loads through here, so "which directories are the corpus" is a
single decision rather than five copies of a glob. Added 2026-09-01 with harness v3.

  CORPUS_DIRS   the live corpus: v2 records that stand plus the v3 (thinking-off) records
  ROBUST_DIRS   the 256-token budget-robustness arm -- reported in its own appendix table,
                never mixed into the corpus counts
  everything else under experiments/results/ (superseded_*, logs, markdown) is ignored

Records without `model` and `objective` (scripted reference policies, the superseded
pre-fix harness) are skipped by `load`; `load_ref` returns the scripted ones.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))

# Two corpus profiles, selected by FF_CORPUS (default below):
#   t256      the v3 corpus: every model, thinking off, 256 new tokens, replies stored
#   legacy96  the 96-token records (v2 four non-hybrid models + v3 thinking-off hybrids)
# The 96-token records stay on disk as the harness-comparison regime (harness_comparison.py).
PROFILES = {
    "t256": ("verda3_t256",),
    "legacy96": ("verda", "verda3", "modal", "daytona"),
}
PROFILE = os.environ.get("FF_CORPUS", "t256")
CORPUS_DIRS = PROFILES[PROFILE]
LEGACY96_DIRS = PROFILES["legacy96"]
ROBUST_DIRS = ("verda3_t256", "verda3_t1024")

SHORT = {"Qwen3-4B-Instruct-2507": "Qwen3-4B", "Qwen3-14B": "Qwen3-14B",
         "Qwen3-32B": "Qwen3-32B", "OLMo-2-0325-32B-Instruct": "OLMo-2-32B",
         "Mistral-7B-Instruct-v0.3": "Mistral-7B",
         "Mistral-Small-24B-Instruct-2501": "Mistral-24B"}
ORDER = ["Qwen3-4B", "Qwen3-14B", "Qwen3-32B", "OLMo-2-32B", "Mistral-7B", "Mistral-24B"]


def short(model: str) -> str:
    tail = model.split("/")[-1]
    return SHORT.get(tail, tail)


def paths(prefix: str, dirs=CORPUS_DIRS) -> list[str]:
    """All record files whose name starts with `<prefix>_`, across the given dirs, sorted."""
    out = []
    for d in dirs:
        out += glob.glob(os.path.join(RESULTS, d, f"{prefix}_*.jsonl"))
    return sorted(out)


def _rows(path: str):
    for ln in open(path):
        ln = ln.strip()
        if ln:
            yield json.loads(ln)


def load(prefix: str, dirs=CORPUS_DIRS, **filt) -> list[dict]:
    """Model-bearing records for one arm prefix, optionally filtered on record fields.

    `model=` may be a full id or a short name; other filters are exact matches.
    """
    want_model = filt.pop("model", None)
    rows = []
    for p in paths(prefix, dirs):
        for r in _rows(p):
            if "model" not in r or "objective" not in r:
                continue
            if want_model is not None and r["model"] != want_model and short(r["model"]) != want_model:
                continue
            if all(r.get(k) == v for k, v in filt.items()):
                r["_file"] = os.path.basename(p)
                r["_dir"] = os.path.basename(os.path.dirname(p))
                rows.append(r)
    return rows


REF_DIRS = ("verda",)   # scripted bisect/hint policies: no LLM, harness-independent, run once (v2)


def load_ref(dirs=REF_DIRS) -> list[dict]:
    """The scripted reference policies (bisect / hint); they carry `agent`, not `model`."""
    return [r for p in paths("ref", dirs) for r in _rows(p)]


def by_model(rows: list[dict], key: str = "tail") -> dict[str, list[dict]]:
    """Group by model. key='tail' -> 'Qwen3-14B'-style ids (the part after the slash);
    key='short' -> paper names; key='full' -> the checkpoint id."""
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        k = (r["model"].split("/")[-1] if key == "tail"
             else short(r["model"]) if key == "short" else r["model"])
        out[k].append(r)
    return dict(out)


def counts(dirs=CORPUS_DIRS) -> dict[str, int]:
    """Episodes per arm prefix (model-bearing + scripted), the number the paper quotes.
    The scripted reference policies (ref_) are counted from REF_DIRS whatever the profile."""
    c: dict[str, int] = defaultdict(int)
    for d in dirs:
        for p in glob.glob(os.path.join(RESULTS, d, "*.jsonl")):
            pre = os.path.basename(p).split("_")[0]
            if pre == "ref" and d not in REF_DIRS:
                continue
            c[pre] += sum(1 for _ in _rows(p))
    if not any(d in REF_DIRS for d in dirs):
        for d in REF_DIRS:
            for p in glob.glob(os.path.join(RESULTS, d, "ref_*.jsonl")):
                c["ref"] += sum(1 for _ in _rows(p))
    return dict(c)
