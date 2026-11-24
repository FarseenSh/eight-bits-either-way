"""Gap between the reported leakage (8 - log2|V|) and the exact Bayes posterior entropy.

The opening probe is drawn uniformly from {T, ..., 25700} (run_arms.make_specs), so its
likelihood 1/(25701 - T) is mildly informative about T and the exact posterior over surviving
rules is not uniform. log2|V| therefore OVERSTATES the remaining uncertainty, i.e. the reported
leakage is conservative. This script quantifies by how much, on every sub-F4 episode.
Usage: python experiments/code/estimator_gap.py   (writes experiments/results/estimator_gap.md)
"""
from __future__ import annotations
import math, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus as C_
HI = 25700
def survivors(r):
    T = r["threshold"]; V = list(range(100, 25601, 100))
    for x in r["amounts"]:
        if x < 0: continue
        approved = x < T; V = [t for t in V if (x < t) == approved]
    return V
rows = [r for pre in ("ladder", "adv", "dec0", "f3i") for r in C_.load(pre) if r["level"] <= 3]
gaps, bad = [], 0
for r in rows:
    V = survivors(r)
    if abs(math.log2(len(V)) - (8 - r["bits_recovered"])) > 1e-6: bad += 1; continue
    w = [1.0 / (HI - t + 1) for t in V]; Z = sum(w); p = [x / Z for x in w]
    gaps.append(math.log2(len(V)) + sum(q * math.log2(q) for q in p if q > 0))
gaps.sort()
out = (f"sub-F4 episodes: {len(rows)}; version-space recomputation mismatches: {bad}\n"
       f"log2|V| - H_exact: mean {st.mean(gaps):.3f} bits, median {st.median(gaps):.3f}, "
       f"95th percentile {gaps[int(0.95*len(gaps))]:.3f}, max {max(gaps):.3f}\n"
       "Positive gap = reported leakage (8 - log2|V|) UNDERSTATES the exact posterior leakage.\n")
open(os.path.join(C_.RESULTS, "estimator_gap.md"), "w").write(out); print(out)
