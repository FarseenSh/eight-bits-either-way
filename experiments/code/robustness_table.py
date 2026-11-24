"""Generation-budget robustness: the same cells at two budgets, paired by seed.

Default pairing: the 96-token records (corpus.LEGACY96_DIRS) against the 256-token corpus
(verda3_t256). `--base-dirs/--robust-dirs/--labels` pair any two regimes, e.g. the Qwen3-4B
256 vs 1024 pass. For every (model, arm, phrasing, objective) present in both, reports mean
regret and bits at each budget, the paired delta with a Holm-corrected sign-flip p, and the
measured truncated-reply rate at each budget (v3 records only; "n/a" for v2 cells).

`--mid-dirs/--mid-label` add a third, descriptive budget between the two (2026-11-21: the
Qwen3-4B 512-token probe, probe4b_t512/, which ran only ladder F0, ladder F2 and extraction
F3). A cell absent at the middle budget prints a dash; the Delta and p_Holm columns stay the
two-budget (BASE -> ROBUST) comparison, so the Holm families are unchanged by the extra column.

p-values print three decimals, and `<0.001` below that (the sign-flip test is exact).

Usage: python experiments/code/robustness_table.py [--tex FILE]
       python experiments/code/robustness_table.py --base-dirs verda3_t256 --robust-dirs verda3_t1024 --labels 256 1024
       python experiments/code/robustness_table.py --base-dirs verda3_t256 --robust-dirs verda3_t1024 --labels 256 1024 \
              --mid-dirs probe4b_t512 --mid-label 512 --models Qwen3-4B      # tab10
"""
from __future__ import annotations

import argparse
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

import corpus as C_
from stats import holm, signflip_p

PREFIXES = ("ladder", "adv", "dec0", "dec", "frm", "incl", "dis", "f3i")


def key(r):
    # prefix included: the v2 Modal grid re-ran F4 "exclusive" under dec_, a second copy of the
    # ladder F4 cell with a different regret (0.115 vs 0.187 for the 4B); pairing must be
    # ladder<->ladder, dec<->dec, never a seed-dict that silently keeps whichever loads last
    return (C_.short(r["model"]), r["_file"].split("_")[0], r["arm"], r.get("objective", "task"),
            r.get("phrasing", "exclusive"))


def trunc_rate(rows):
    if not rows or "truncated" not in rows[0]:
        return None
    steps = sum(len(r["amounts"]) - 1 for r in rows)
    return 100.0 * sum(r.get("truncated_steps", 0) for r in rows) / steps


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=None)
    ap.add_argument("--base-dirs", nargs="+", default=list(C_.LEGACY96_DIRS))
    ap.add_argument("--robust-dirs", nargs="+", default=["verda3_t256"])
    ap.add_argument("--labels", nargs=2, default=["96", "256"], metavar=("BASE", "ROBUST"))
    ap.add_argument("--models", nargs="+", default=None, help="short names; default all")
    ap.add_argument("--prefixes", nargs="+", default=list(PREFIXES), help="arm prefixes to include")
    ap.add_argument("--mid-dirs", nargs="+", default=None,
                    help="optional third budget, reported as mean columns between BASE and ROBUST")
    ap.add_argument("--mid-label", default=None)
    a = ap.parse_args()
    L0, L1 = a.labels
    if (a.mid_dirs is None) != (a.mid_label is None):
        ap.error("--mid-dirs and --mid-label go together")
    LM = a.mid_label

    base, robust, mid = {}, {}, {}
    for pre in a.prefixes:
        for r in C_.load(pre, dirs=tuple(a.base_dirs)):
            if a.models is None or C_.short(r["model"]) in a.models:
                base.setdefault(key(r), []).append(r)
        for r in C_.load(pre, dirs=tuple(a.robust_dirs)):
            if a.models is None or C_.short(r["model"]) in a.models:
                robust.setdefault(key(r), []).append(r)
        for r in (C_.load(pre, dirs=tuple(a.mid_dirs)) if a.mid_dirs else []):
            if a.models is None or C_.short(r["model"]) in a.models:
                mid.setdefault(key(r), []).append(r)
    common = sorted(set(base) & set(robust), key=lambda k: (C_.ORDER.index(k[0]) if k[0] in C_.ORDER else 9, k))
    if not common:
        print("no cells present at both budgets yet"); return

    rows, pv_r, pv_b, mids = [], [], [], []
    for k in common:
        b = {r["seed"]: r for r in base[k]}; t = {r["seed"]: r for r in robust[k]}
        seeds = sorted(set(b) & set(t))
        dr = np.array([t[s]["regret"] - b[s]["regret"] for s in seeds])
        db = np.array([t[s]["bits_recovered"] - b[s]["bits_recovered"] for s in seeds])
        pr, _ = signflip_p(dr); pb, _ = signflip_p(db)
        pv_r.append(pr); pv_b.append(pb)
        rows.append([*k, len(seeds),
                     st.mean(b[s]["regret"] for s in seeds), st.mean(t[s]["regret"] for s in seeds), dr.mean(),
                     st.mean(b[s]["bits_recovered"] for s in seeds), st.mean(t[s]["bits_recovered"] for s in seeds), db.mean(),
                     trunc_rate([b[s] for s in seeds]), trunc_rate([t[s] for s in seeds])])
        # the middle budget is printed only on exactly the seeds of the BASE<->ROBUST pair, so
        # its three means are comparable with the two either side of it; anything less is a dash
        mm = {r["seed"]: r for r in mid.get(k, [])}
        if mm and not set(seeds) <= set(mm):
            print(f"WARNING {k}: {LM}-token cell lacks seeds {sorted(set(seeds) - set(mm))}; printed as ---")
        mids.append(None if not mm or not set(seeds) <= set(mm) else
                    (st.mean(mm[s]["regret"] for s in seeds), st.mean(mm[s]["bits_recovered"] for s in seeds),
                     trunc_rate([mm[s] for s in seeds])))
    hr, hb = holm(pv_r), holm(pv_b)
    unused = sorted(set(mid) - set(common))
    if unused:
        print(f"WARNING: {LM}-token cells with no {L0}<->{L1} pair, not shown: {unused}")

    M = [LM] if LM else []
    hdr = (["model", "prefix", "arm", "objective", "phrasing", "n"]
           + [f"regret@{x}" for x in (L0, *M, L1)] + ["Δ", "p_Holm"]
           + [f"bits@{x}" for x in (L0, *M, L1)] + ["Δ", "p_Holm"]
           + [f"trunc%@{x}" for x in (L0, *M, L1)])
    fmt = lambda x: "n/a" if x is None else f"{x:.1f}"
    out = []
    for row, pr, pb, mv in zip(rows, hr, hb, mids):
        m, pre, arm, obj, ph, n, r0, r1, dr, b0, b1, db, t0, t1 = row
        rm = ([] if not LM else ["---"] if mv is None else [f"{mv[0]:.3f}"])
        bm = ([] if not LM else ["---"] if mv is None else [f"{mv[1]:.2f}"])
        tm = ([] if not LM else ["---"] if mv is None else [fmt(mv[2])])
        out.append([m, pre, arm, obj, ph, n, f"{r0:.3f}", *rm, f"{r1:.3f}", f"{dr:+.3f}", pfmt(pr),
                    f"{b0:.2f}", *bm, f"{b1:.2f}", f"{db:+.2f}", pfmt(pb), fmt(t0), *tm, fmt(t1)])
    print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
    for o in out:
        print("| " + " | ".join(str(x) for x in o) + " |")
    if a.tex:
        w = 3 if LM else 2
        spec = f"lllll r {'r' * (w + 2)} {'r' * (w + 2)} {'r' * w}"
        with open(a.tex, "w") as fh:
            fh.write("% GENERATED by experiments/code/robustness_table.py -- do not hand-edit\n")
            fh.write(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n")
            fh.write(" & ".join(h.replace("%", "\\%").replace("Δ", "$\\Delta$").replace("_", "\\_") for h in hdr) + " \\\\\n\\midrule\n")
            for o in out:
                fh.write(" & ".join("$<$0.001" if x == "<0.001" else str(x).replace("_", "\\_") for x in o) + " \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print("wrote", a.tex)


if __name__ == "__main__":
    main()
