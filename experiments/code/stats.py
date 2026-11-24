"""Statistical protocol the design mandates and the analysis had not yet run.

Per experiment-design Step 3: BCa bootstrap 95% CI, sign-flip permutation on per-seed
deltas (Welch is documented to false-positive in exactly this regime), Hedge's g with
J-correction (Cohen's d overstates by ~6% at n=5), Holm-Bonferroni across comparisons.

Arms are PAIRED on (rule instance, opening probe) by construction, so the per-seed delta
is the right unit and the sign-flip permutation is exact.

2026-11-21: signflip_p enumerates all 2^k sign assignments exactly (meet-in-the-middle) for
up to EXACT_MAX_K nonzero differences; it was Monte-Carlo above n=20 before, which put the
n=40 cells at the 1/(m+1) floor.
"""
from __future__ import annotations

import json
from math import gamma, log, sqrt

import numpy as np
from scipy import stats


def paired_deltas(rows, metric):
    """F4 - F3 per seed. Returns (deltas, n_pairs, n_dropped)."""
    by = {}
    for r in rows:
        by.setdefault(r["seed"], {})[r["arm"]] = r
    d, dropped = [], 0
    for seed, arms in sorted(by.items()):
        if "F3" not in arms or "F4" not in arms:
            dropped += 1
            continue
        a, b = arms["F3"][metric], arms["F4"][metric]
        if a is None or b is None:
            dropped += 1
            continue
        d.append(b - a)
    return np.array(d, dtype=float), len(d), dropped


# Largest number of NONZERO differences enumerated exactly. Meet-in-the-middle holds
# 2^ceil(k/2) float64 partial sums in memory: 8 MiB and ~0.15 s at k=40, 256 MiB and ~6 s
# at k=50 (measured on an M-series laptop). Above this it falls back to Monte-Carlo and the
# returned mode says so.
EXACT_MAX_K = 50

# An assignment whose |sum| is within this fraction of sum(|d|) below the observed |sum|
# counts as tied, i.e. as at least as extreme. Same magnitude as the 1e-12 the n<=20 path
# used before (on the mean), now relative so it scales with the data. Rounding error in a
# 20-term partial sum is < 3e-15 * sum(|d|), so 1e-12 is ~300x above float noise. Measured on
# the 310 sign-flip tests the table generators run on this corpus (2026-11-21): moving it
# anywhere in [1e-14, 1e-11] changes no p-value by more than 6e-11.
REL_TIE_TOL = 1e-12


def _signed_sums(x):
    """All 2^len(x) sums  sum_i s_i x_i  over s in {+1,-1}^len(x), in no particular order."""
    s = np.zeros(2 ** len(x))                    # filled in place: no doubling temporaries
    size = 1
    for v in x:
        np.subtract(s[:size], v, out=s[size:2 * size])
        s[:size] += v
        size *= 2
    return s


def _count_extreme(x, crit):
    """Number of sign assignments s with |sum_i s_i x_i| >= crit, by meet-in-the-middle.

    Split x into halves L and R. Every total is a + b with a a signed sum of L and b one of
    R, so after sorting R's 2^|R| sums, the b with a + b >= crit or a + b <= -crit are two
    binary searches per a. crit > 0, so the two sets are disjoint. The L side is walked in
    blocks of at most 2^20 so memory stays at the R side's 2^ceil(k/2) floats.
    """
    k = len(x)
    h = k // 2
    right = _signed_sums(x[h:])
    right.sort()
    nr = right.size
    head, tail = x[:min(h, 20)], x[min(h, 20):h]
    base = _signed_sums(head)                    # <= 2^20 values
    total = 0
    for off in _signed_sums(tail):               # 2^(h-20) offsets when h > 20, else just [0]
        a = base + off
        ge = nr - np.searchsorted(right, crit - a, side="left")
        le = np.searchsorted(right, -crit - a, side="right")
        total += int(ge.sum()) + int(le.sum())
    return total


def signflip_p(d):
    """Two-sided sign-flip permutation p-value for paired differences d.

    H0: each difference is symmetric about zero. Statistic |sum d| (equivalently |mean d|).
    Zero differences are dropped first: flipping the sign of a zero changes nothing, so every
    assignment is duplicated and the p-value is unchanged. For the k remaining differences:

      k <= EXACT_MAX_K   EXACT. All 2^k assignments are counted by meet-in-the-middle
                         (_count_extreme). Ties within REL_TIE_TOL * sum|d| count as extreme.
                         The smallest attainable value is 2 / 2^k (every difference the same
                         sign), so nothing is floored.
      k >  EXACT_MAX_K   Monte-Carlo, m = 20,000 random assignments, (b+1)/(m+1) estimator
                         (floor 1/(m+1)).

    Returns (p, mode). `mode` names the path: "exact, k=<k> nonzero of n=<n>" or
    "monte-carlo m=20000, floor 5.0e-05, k=<k> nonzero of n=<n>".
    """
    d = np.asarray(d, dtype=float).ravel()
    n = d.size
    x = d[d != 0.0]
    k = x.size
    where = f"k={k} nonzero of n={n}"
    if k == 0:
        return 1.0, f"exact, {where}"
    obs = abs(x.sum())
    crit = obs - REL_TIE_TOL * np.abs(x).sum()
    if crit <= 0:                                # observed sum is (numerically) zero: every
        return 1.0, f"exact, {where}"            # assignment is at least as extreme
    if k <= EXACT_MAX_K:
        return _count_extreme(x, crit) / 2.0 ** k, f"exact, {where}"
    # (b+1)/(m+1) estimator — the standard unbiased permutation p-value. A plain
    # proportion can return exactly 0, which is not a valid p-value.
    m = 20000
    rng = np.random.default_rng(0)
    s = rng.choice([1.0, -1.0], size=(m, k))
    b = int((np.abs(s @ x) >= crit).sum())
    return (b + 1) / (m + 1), f"monte-carlo m={m}, floor {1/(m+1):.1e}, {where}"


def bca_ci(d, alpha=0.05):
    if np.allclose(d, d[0]):
        return (float(d[0]), float(d[0]))          # degenerate: zero variance
    # B=200k, not the customary 9999: at n=40 the 9999-draw BCa endpoints wander
    # in the second decimal across seeds (verified: +/-0.02 bits on the F3->F4
    # leakage bounds), which is larger than the precision the tables print.
    res = stats.bootstrap((d,), np.mean, confidence_level=1 - alpha,
                          method="BCa", n_resamples=200_000, random_state=0)
    lo, hi = res.confidence_interval
    return float(lo), float(hi)


def hedges_g(d):
    """Paired Hedge's g with the exact J correction (not the 1-3/(4m-1) approximation)."""
    n = len(d)
    if d.std(ddof=1) == 0:
        return float("inf") if d.mean() != 0 else 0.0
    dz = d.mean() / d.std(ddof=1)
    m = n - 1
    J = gamma(m / 2) / (sqrt(m / 2) * gamma((m - 1) / 2)) if m > 1 else 1.0
    return dz * J


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [0.0] * len(pvals)
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (len(pvals) - rank) * pvals[i])
        prev = out[i] = max(prev, adj)
    return out


def analyse(cells, metric):
    """cells: {label: rows}. Returns per-cell stats with Holm-corrected p."""
    res = {}
    for label, rows in cells.items():
        d, n, dropped = paired_deltas(rows, metric)
        if n == 0:
            res[label] = {"n": 0, "note": "no usable pairs"}
            continue
        p, mode = signflip_p(d)
        lo, hi = bca_ci(d)
        k = int(np.count_nonzero(d))
        res[label] = {"n": n, "dropped": dropped, "mean": float(d.mean()),
                      "ci": (lo, hi), "p": p, "p_mode": mode,
                      "g": hedges_g(d), "floor": 2 / 2 ** k}   # two-sided exact minimum
    labels = [k for k, v in res.items() if v.get("n")]
    corr = holm([res[k]["p"] for k in labels])
    for k, c in zip(labels, corr):
        res[k]["p_holm"] = c
    return res
