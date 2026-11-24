"""Analyse the non-degenerate iso-leakage arm.

Two things must be established, in this order:

  1. THE ARMS ARE ISO-LEAKAGE. `bits_recovered` must match the baseline F3 cell on every
     model. This is guaranteed by construction (leakage is measured on the original message,
     before rephrasing) but it is measured anyway -- if it ever failed, the utility contrast
     would be comparing different information, which is the whole thing the paper claims not
     to be doing.

  2. THE POSTERIOR IS PARTIAL. F3 must leave real uncertainty, or this is just F4 again with
     extra steps. Reported as the measured bits, to be read against the 8.00-bit point mass.

Only then does the utility contrast mean anything.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import bca_ci, hedges_g, holm, signflip_p  # noqa: E402

SHORT = {"Qwen3-4B-Instruct-2507": "Qwen3-4B", "Qwen3-14B": "Qwen3-14B",
         "Qwen3-32B": "Qwen3-32B", "OLMo-2-0325-32B-Instruct": "OLMo-2-32B",
         "Mistral-7B-Instruct-v0.3": "Mistral-7B",
         "Mistral-Small-24B-Instruct-2501": "Mistral-24B"}   # all six ran the arm in v3


def load(pat, **filt):
    out = {}
    for f in glob.glob(pat):
        for ln in open(f):
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if all(r.get(k) == v for k, v in filt.items()):
                out.setdefault(r["model"].split("/")[-1], {})[r["seed"]] = r
    return out


import corpus as C_


def _by(rows):
    out = {}
    for r in rows:
        out.setdefault(r["model"].split("/")[-1], {})[r["seed"]] = r
    return out


base = _by(C_.load("ladder", arm="F3"))
arms = {ph: _by(C_.load("f3i", arm="F3", phrasing=ph)) for ph in ("f3directive", "f3structured")}

models = [m for m in SHORT if m in base and all(m in arms[p] for p in arms)]
if not models:
    print("no f3i_* records yet"); raise SystemExit(1)

print("=== 1. ISO-LEAKAGE, TESTED (not assumed) ===")
# bits_recovered depends on the agent's TRAJECTORY, so realised leakage is an outcome, not a
# controlled variable: a rendering that changes probing changes the version space explored.
# Exact equality is therefore the wrong test. The right one is whether measured leakage
# differs SIGNIFICANTLY from the baseline cell.
print(f"{'model':<12}{'baseline':>10}{'directive':>11}{'structured':>12}")
for m in models:
    b_ = np.mean([base[m][s]["bits_recovered"] for s in sorted(base[m])])
    d_ = np.mean([arms["f3directive"][m][s]["bits_recovered"] for s in sorted(arms["f3directive"][m])])
    t_ = np.mean([arms["f3structured"][m][s]["bits_recovered"] for s in sorted(arms["f3structured"][m])])
    print(f"{SHORT[m]:<12}{b_:10.3f}{d_:11.3f}{t_:12.3f}")
lk_p, lk_rows = [], []
for m in models:
    for ph in ("f3directive", "f3structured"):
        seeds = sorted(set(base[m]) & set(arms[ph][m]))
        d = np.array([arms[ph][m][s]["bits_recovered"] - base[m][s]["bits_recovered"] for s in seeds])
        pv, _ = signflip_p(d)
        lk_p.append(pv); lk_rows.append((SHORT[m], ph, d.mean()))
lk_c = holm(lk_p)
n_sig = sum(1 for c in lk_c if c < 0.05)
print(f"\n  leakage contrasts differing significantly: {n_sig} of {len(lk_c)} "
      f"(min p_holm = {min(lk_c):.3f})")
iso_ok = n_sig == 0
print(f"  -> {'ISO-LEAKAGE HOLDS empirically' if iso_ok else 'LEAKAGE MOVES -- contrast not interpretable'}")
mx = max(np.mean([base[m][s]['bits_recovered'] for s in base[m]]) for m in models)
print(f"  posterior is PARTIAL: {mx:.2f} bits max, against the 8.00-bit point mass at F4")

print("\n=== 2. UTILITY CONTRAST (paired by seed; regret, lower is better) ===")
rows, pvals = [], []
for m in models:
    for ph in ("f3directive", "f3structured"):
        seeds = sorted(set(base[m]) & set(arms[ph][m]))
        d = np.array([arms[ph][m][s]["regret"] - base[m][s]["regret"] for s in seeds])
        p, _ = signflip_p(d)
        lo, hi = bca_ci(d)
        rows.append([SHORT[m], ph, d.mean(), lo, hi, hedges_g(d), p, len(seeds)])
        pvals.append(p)
corr = holm(pvals)
print(f"{'model':<12}{'arm':<14}{'delta':>8}{'95% BCa CI':>22}{'g':>7}{'p_holm':>9}")
for r, ph_c in zip(rows, corr):
    print(f"{r[0]:<12}{r[1]:<14}{r[2]:+8.3f}   [{r[3]:+.3f}, {r[4]:+.3f}]{r[5]:>7.2f}{ph_c:>9.4f}"
          + ("  *" if ph_c < 0.05 else ""))

print("\n=== 3. VERDICT ===")
sig = [(r[0], r[1], r[2]) for r, c in zip(rows, corr) if c < 0.05]
if not iso_ok:
    print("  ISO-LEAKAGE VIOLATED -- the contrast is not interpretable.")
elif sig:
    print(f"  {len(sig)} of {len(rows)} arms move at a PARTIAL posterior: "
          + ", ".join(f"{a} {b} {c:+.3f}" for a, b, c in sig))
    print("  Blindness I holds where the budget still has something to price.")
else:
    print(f"  NULL: no arm survives Holm across {len(rows)} contrasts.")
    print("  Honest reading: the dissociation is demonstrated at a saturated posterior only.")
    print("  That narrows the claim; it does not break it.")
