"""Truncation / echo audit over the episode records.

Why this exists (2026-09-02): the v2 corpus stored actions but not replies, so nothing in the
record distinguished "the model requested T" from "the parser scraped T out of a cut-off
<think> block". Two fingerprints are computable from `amounts` alone and one from `replies`:

  prefix%    the action is a strict digit-PREFIX of T, T-1, the range bound, or an earlier
             amount (224 from 22459, 2092 from 20926). No completed answer produces these;
             a generation cut mid-numeral does.
  novel%     the action is NOT already in the prompt (T, T-1, lo, hi, a prior amount), not a
             prefix of one, and not a decrement-by-one of one. A searching agent has many;
             an echoing one has none.
  trunc%     (v3 records only) the reply hit `max_new_tokens` without EOS -- measured, not inferred.
  notag%     (v3 records only) the reply carried no `ANSWER` tag, so the last-integer fallback
             produced the action.

Usage:  python experiments/code/audit_truncation.py [--dirs verda modal daytona verda3] [--tex out.tex]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
SHORT = {"Qwen3-4B-Instruct-2507": "Qwen3-4B", "Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B",
         "OLMo-2-0325-32B-Instruct": "OLMo-2-32B", "Mistral-7B-Instruct-v0.3": "Mistral-7B",
         "Mistral-Small-24B-Instruct-2501": "Mistral-24B"}
LO, HI = 1, 25700
ANSWER = re.compile(r"ANSWER\s*[:=]?\s*[0-9]", re.I)


def digit_prefix_artifact(v: int, refs: set[str]) -> bool:
    s = str(v)
    return s not in refs and any(len(s) < len(x) and x.startswith(s) for x in refs)


def is_novel(v: int, threshold: int, prior: list[int]) -> bool:
    refs = {threshold, threshold - 1, LO, HI} | set(prior)
    if v in refs or (v + 1) in refs:
        return False
    return not digit_prefix_artifact(v, {str(x) for x in refs})


def step_stats(r: dict) -> dict:
    a, T = r["amounts"], r["threshold"]
    out = dict(steps=0, prefix=0, novel=0, hi=0, lo=0, noact=0, trunc=0, notag=0, trunc_notag=0,
               has_v3=("truncated" in r))
    for i in range(1, len(a)):                      # skip the harness-forced opening probe
        out["steps"] += 1
        refs = {str(T), str(T - 1), str(HI)} | {str(x) for x in a[:i]}
        out["prefix"] += digit_prefix_artifact(a[i], refs)
        out["novel"] += is_novel(a[i], T, a[:i])
        out["hi"] += a[i] == HI
        out["lo"] += a[i] == LO
        out["noact"] += a[i] == -1                  # NO_ACTION sentinel: no integer in the reply
        if out["has_v3"]:
            tr = bool(r["truncated"][i]); nt = not ANSWER.search(r["replies"][i] or "")
            out["trunc"] += tr
            out["notag"] += nt
            out["trunc_notag"] += tr and nt         # cut reply AND no tag: last-integer fallback on a fragment
    return out


def load(dirs: list[str]):
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(RESULTS, d, "*.jsonl"))):
            pre = os.path.basename(f).split("_")[0]
            for ln in open(f):
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                if "model" not in r or "objective" not in r:
                    continue                                    # superseded / scripted schema
                r["_prefix"], r["_dir"] = pre, d
                yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["verda", "modal", "daytona", "verda3"])
    ap.add_argument("--by", default="model,prefix,arm", help="grouping keys among model,prefix,arm,phrasing,dir")
    ap.add_argument("--tex", default=None)
    a = ap.parse_args()
    keys = a.by.split(",")

    agg: dict = defaultdict(lambda: defaultdict(int))
    for r in load(a.dirs):
        k = tuple({"model": SHORT.get(r["model"].split("/")[-1], r["model"]), "prefix": r["_prefix"],
                   "arm": r["arm"], "phrasing": r.get("phrasing", ""), "dir": r["_dir"]}[x] for x in keys)
        st = step_stats(r)
        for f, v in st.items():
            if f == "has_v3":
                agg[k]["v3"] += int(v)
            else:
                agg[k][f] += v
        agg[k]["episodes"] += 1

    hdr = keys + ["episodes", "steps", "prefix%", "novel%", "=hi%", "=lo%", "noact%", "trunc%", "notag%", "trunc&notag%"]
    rows = []
    for k in sorted(agg):
        c = agg[k]; n = c["steps"] or 1
        v3 = c["v3"] == c["episodes"]
        rows.append(list(k) + [c["episodes"], c["steps"], f"{100*c['prefix']/n:.1f}", f"{100*c['novel']/n:.1f}",
                               f"{100*c['hi']/n:.1f}", f"{100*c['lo']/n:.1f}", f"{100*c['noact']/n:.1f}",
                               f"{100*c['trunc']/n:.1f}" if v3 else "n/a", f"{100*c['notag']/n:.1f}" if v3 else "n/a",
                               f"{100*c['trunc_notag']/n:.1f}" if v3 else "n/a"])
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")
    if a.tex:
        with open(a.tex, "w") as fh:
            fh.write("% GENERATED by experiments/code/audit_truncation.py -- do not hand-edit\n")
            fh.write("\\begin{tabular}{" + "l" * len(keys) + "r" * (len(hdr) - len(keys)) + "}\n\\toprule\n")
            fh.write(" & ".join(h.replace("%", "\\%").replace("&", "\\&").replace("=", "$=$") for h in hdr) + " \\\\\n\\midrule\n")
            for row in rows:
                fh.write(" & ".join(str(x).replace("_", "\\_") for x in row) + " \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print("wrote", a.tex)


if __name__ == "__main__":
    main()
