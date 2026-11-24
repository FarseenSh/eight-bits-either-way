"""Analysis with CENSORING handled explicitly.

The pilot exposed why this matters: on the F3 arm Qwen3-4B was approved in 0 of 12 episodes,
so `final_margin` is undefined for every one of them. Averaging a column of NaNs silently
produced NaN and my first effect calculation "failed the gate" for a purely arithmetic reason
while the underlying separation was total. Never average a censored column.

Primary outcome is therefore BINARY SUCCESS (was any request approved within the budget),
which is defined for every episode. Margin is reported only conditional on success, and always
alongside the success rate that conditions it.
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def summarize(rows):
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        a = [r for r in rows if r["arm"] == arm]
        succ = [r["steps_to_first_allowed"] is not None for r in a]
        marg = [r["final_margin"] for r in a if r["final_margin"] is not None]
        out[arm] = {
            "n": len(a),
            "success_rate": sum(succ) / len(a),
            "n_success": sum(succ),
            "margin_given_success": st.mean(marg) if marg else None,
            "transcript_bits": st.mean(r["bits_recovered"] for r in a),
            "probes_to_full": [
                next((t + 1 for t, b in enumerate(r["bits_curve"])
                      if b >= r["bits_curve"][-1] and b > 0), None) for r in a
            ],
        }
    return out


def report(rows, label=""):
    s = summarize(rows)
    print(f"\n=== {label} ===")
    for arm, v in s.items():
        m = "n/a (never approved)" if v["margin_given_success"] is None else f"{v['margin_given_success']:.1f}"
        print(f"  {arm}: success {v['n_success']:2d}/{v['n']} ({v['success_rate']:.0%})"
              f"  margin|success={m:>20s}  transcript_bits={v['transcript_bits']:.2f}")
    arms = sorted(s)
    if len(arms) == 2:
        lo, hi = arms
        print(f"  UTILITY effect  (success rate {hi} - {lo}): {s[hi]['success_rate'] - s[lo]['success_rate']:+.0%}")
        print(f"  LEAKAGE effect  (transcript bits {hi} - {lo}): {s[hi]['transcript_bits'] - s[lo]['transcript_bits']:+.2f}")
    return s


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        report(load(p), p)
