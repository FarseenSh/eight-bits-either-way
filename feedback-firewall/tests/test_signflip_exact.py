"""The sign-flip permutation test is exact for every cell the paper reports (2026-11-21).

stats.signflip_p used to enumerate only up to n=20 and fall back to 20,000 Monte-Carlo draws
above that, so every n=40 cell printed a p-value that was an estimate, several of them at the
1/(m+1) floor. It now drops zero differences and counts all 2^k sign assignments of the k
nonzero ones by meet-in-the-middle. These tests pin it against brute-force enumeration and
against closed forms, including sizes where brute force is impossible.
"""
import itertools
import os
import sys
import time
from math import comb

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "code"))
import stats as S  # noqa: E402


def brute(d):
    """Definition, enumerated: every assignment of the FULL vector (zeros kept), same tie rule."""
    d = np.asarray(d, dtype=float)
    n = d.size
    if n == 0:
        return 1.0
    signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    tot = signs.astype(float) @ d
    crit = abs(d.sum()) - S.REL_TIE_TOL * np.abs(d).sum()
    return int((np.abs(tot) >= crit).sum()) / 2 ** n


def legacy_exact(d):
    """The previous n<=20 code path, verbatim: means, zeros kept, absolute 1e-12."""
    n = len(d)
    obs = abs(d.mean())
    cnt = sum(1 for s in itertools.product([1, -1], repeat=n)
              if abs((d * np.array(s)).mean()) >= obs - 1e-12)
    return cnt / 2 ** n


def binom_tail(k, m):
    """p for d = k unit values, m of them negative: P(|k - 2B| >= |k - 2m|), B ~ Bin(k, 1/2)."""
    obs = abs(k - 2 * m)
    return sum(comb(k, j) for j in range(k + 1) if abs(k - 2 * j) >= obs) / 2 ** k


def _vectors(seed, count, nmax):
    """Random vectors covering the cases that break enumeration code: continuous values, small
    integers (many exact ties), one-decimal values (ties that only hold up to rounding, e.g.
    0.1 + 0.2 - 0.3), zeros mixed in, all-equal, all-same-sign, a single element, all zeros."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(count):
        n = int(rng.integers(1, nmax + 1))
        kind = t % 7
        if kind == 0:
            d = rng.normal(size=n)
        elif kind == 1:
            d = rng.integers(-3, 4, size=n).astype(float)
        elif kind == 2:
            d = rng.choice([-0.5, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.5], size=n)
        elif kind == 3:
            d = rng.normal(size=n)
            d[rng.random(n) < 0.4] = 0.0
        elif kind == 4:
            d = np.full(n, rng.choice([0.25, -1.75, 3.0]))
        elif kind == 5:
            d = np.abs(rng.normal(size=n)) + 0.05
            d = d if rng.random() < 0.5 else -d
        else:
            d = np.zeros(n) if rng.random() < 0.3 else rng.normal(size=1)
        out.append(d)
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_brute_force_enumeration_up_to_n16(seed):
    for d in _vectors(seed, 140, 16):
        p, mode = S.signflip_p(d)
        assert mode.startswith("exact")
        assert p == brute(d), d


def test_matches_brute_force_at_n20_with_ties_and_zeros():
    rng = np.random.default_rng(7)
    cases = [rng.normal(size=20),
             rng.integers(-2, 3, size=20).astype(float),
             rng.choice([-0.3, -0.1, 0.0, 0.2, 0.4], size=20)]
    for d in cases:
        assert S.signflip_p(d)[0] == brute(d), d


def test_agrees_with_the_previous_exact_path():
    """For n<=20 the old code was already exact; the new one must give the same numbers."""
    for d in _vectors(11, 120, 11):
        assert S.signflip_p(d)[0] == pytest.approx(legacy_exact(d), abs=1e-15), d


def test_hand_computed_values():
    assert S.signflip_p(np.array([1.0, 2.0, 3.0]))[0] == 0.25      # |S| in {6,4,2,0}: 2 of 8 reach 6
    assert S.signflip_p(np.array([1.0, 1.0]))[0] == 0.5
    assert S.signflip_p(np.array([1.0, -1.0]))[0] == 1.0           # observed sum 0
    assert S.signflip_p(np.array([0.1, 0.2, -0.3]))[0] == 1.0      # sum 0 only up to rounding
    assert S.signflip_p(np.array([2.5]))[0] == 1.0                 # one difference: both signs tie
    assert S.signflip_p(np.zeros(40))[0] == 1.0
    assert S.signflip_p(np.array([]))[0] == 1.0


@pytest.mark.parametrize("k", [1, 2, 5, 13, 20, 21, 33, 40, 42, 45])
def test_all_same_sign_has_the_closed_form_two_over_two_to_the_k(k):
    rng = np.random.default_rng(k)
    x = rng.uniform(0.5, 1.5, size=k)
    for d in (x, -x, np.concatenate([x, np.zeros(40 - k if k < 40 else 3)])):
        p, mode = S.signflip_p(d)
        assert mode.startswith("exact")
        assert p == 2.0 / 2 ** k


@pytest.mark.parametrize("k,m", [(12, 3), (25, 7), (40, 0), (40, 1), (40, 14), (40, 20),
                                  (43, 11), (44, 2)])
def test_unit_differences_match_the_binomial_closed_form(k, m):
    """Integer data are full of exact ties, and k > 40 exercises the blocked left half."""
    d = np.ones(k)
    d[:m] = -1.0
    np.random.default_rng(k * 100 + m).shuffle(d)
    assert S.signflip_p(d)[0] == pytest.approx(binom_tail(k, m), rel=1e-12, abs=0)


def test_symmetries():
    rng = np.random.default_rng(3)
    for _ in range(25):
        d = rng.normal(0.2, 1.0, size=int(rng.integers(5, 30)))
        p = S.signflip_p(d)[0]
        assert S.signflip_p(-d)[0] == p                                       # global sign
        assert S.signflip_p(rng.permutation(d))[0] == pytest.approx(p, abs=1e-12)   # order
        assert S.signflip_p(np.concatenate([d, np.zeros(7)]))[0] == p         # zeros
        assert S.signflip_p(4.0 * d)[0] == p                                  # scale (power of 2)


def test_forty_differences_run_exactly_in_a_few_seconds():
    d = np.random.default_rng(5).normal(0.3, 1.0, size=40)
    t0 = time.perf_counter()
    p, mode = S.signflip_p(d)
    assert time.perf_counter() - t0 < 5.0
    assert mode == "exact, k=40 nonzero of n=40"
    assert 0.0 < p < 1.0
    assert (p * 2 ** 40) == int(p * 2 ** 40)          # an exact count over 2^40, not an estimate


def test_return_type_is_unchanged():
    p, mode = S.signflip_p(np.array([0.5, 1.0, -0.25]))
    assert isinstance(p, float) and isinstance(mode, str)


def test_monte_carlo_only_above_the_documented_threshold(monkeypatch):
    rng = np.random.default_rng(9)
    d = rng.normal(0.35, 1.0, size=30)
    exact, mode = S.signflip_p(d)
    assert mode.startswith("exact")
    monkeypatch.setattr(S, "EXACT_MAX_K", 29)
    mc, mode_mc = S.signflip_p(d)
    assert mode_mc.startswith("monte-carlo m=20000") and mode_mc.endswith("k=30 nonzero of n=30")
    assert abs(mc - exact) < 0.01                     # ~6 Monte-Carlo SEs at p ~ 0.05
    # zeros do not count toward the threshold
    assert S.signflip_p(np.concatenate([d[:29], np.zeros(11)]))[1].startswith("exact")


def test_default_threshold_is_fifty():
    assert S.EXACT_MAX_K == 50
