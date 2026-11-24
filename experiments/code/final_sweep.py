"""Final statistical sweep over the corpus.

Four pre-registered families, each Holm-corrected WITHIN family (the families test
different claims, so correcting across them would be over-conservative):

  A  DISCLOSURE CLIFF (primary)  F3 -> F4 leakage, per model
  B  UTILITY AT THE CLIFF        F3 -> F4 regret,  per model
  C  PHRASING INTERVENTION       exclusive -> inclusive regret, treatment + control
  D  ADVERSARIAL OBJECTIVE       task -> adversarial leakage, per model x rung
  F  THE ZERO-INFORMATION RUNG   F2 -> F3 regret and leakage, per model (added 2026-09-02:
                                 F3 adds only sigma(A)-measurable fields, so this is the
                                 non-degenerate iso-information pair; the v3 corpus shows
                                 Qwen3-14B collapsing on it)

Pairing is on `seed` throughout: every arm sees the same rule instance and the same
opening probe by construction, so the per-seed delta is the correct unit and the
sign-flip permutation is exact in principle (Monte-Carlo above n=20 for tractability).

Loads through corpus.py (2026-09-01): the corpus is whatever lives in corpus.CORPUS_DIRS,
so superseding an arm is a file move, not an edit here.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import corpus as C_
from stats import bca_ci, hedges_g, holm, signflip_p

OUT_PATH = os.path.join(C_.RESULTS, "final_sweep.json")


def delta(rows_a, rows_b, metric):
    """Per-seed (b - a). Both sides keyed by seed; unmatched seeds dropped."""
    A = {r["seed"]: r[metric] for r in rows_a}
    B = {r["seed"]: r[metric] for r in rows_b}
    d, dropped = [], 0
    for s in sorted(set(A) | set(B)):
        if s not in A or s not in B or A[s] is None or B[s] is None:
            dropped += 1
            continue
        d.append(B[s] - A[s])
    return np.array(d, dtype=float), dropped


def cell(rows_a, rows_b, metric):
    d, dropped = delta(rows_a, rows_b, metric)
    if len(d) == 0:
        return {"n": 0}
    p, mode = signflip_p(d)
    lo, hi = bca_ci(d)
    return {"n": len(d), "dropped": dropped, "mean": float(d.mean()),
            "ci": (lo, hi), "p": p, "p_mode": mode, "g": hedges_g(d)}


def report(title, cells, metric, note=""):
    print(f"\n{'='*94}\n{title}   [metric: {metric}]")
    if note:
        print(note)
    print("=" * 94)
    live = {k: v for k, v in cells.items() if v.get("n")}
    if live:
        for k, c in zip(live, holm([v["p"] for v in live.values()])):
            live[k]["p_holm"] = c
    print(f"{'comparison':<44}{'Δ':>9}{'95% BCa CI':>22}{'g':>9}{'p_holm':>10}")
    print("-" * 94)
    for k, v in cells.items():
        if not v.get("n"):
            print(f"{k:<44}{'— no pairs —':>50}")
            continue
        g = v["g"]
        gs = "  inf" if np.isinf(g) else f"{g:6.2f}"
        star = "  ***" if v["p_holm"] < 0.001 else ("  **" if v["p_holm"] < 0.01
               else ("  *" if v["p_holm"] < 0.05 else "   ns"))
        print(f"{k:<44}{v['mean']:>+9.3f}"
              f"{f'[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]':>22}"
              f"{gs:>9}{v['p_holm']:>10.2e}{star}")
    return cells


def sub(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


out = {}
lad = C_.load("ladder")
incl = C_.load("incl")
dec_incl = C_.load("dec", phrasing="inclusive")
adv = C_.load("adv")
phr = C_.load("phr")            # v2 within-GPU pairs on Modal; empty once superseded
models = sorted({r["model"] for r in lad})

# ---- A: the disclosure cliff (PRIMARY, pre-registered) -----------------------
A = {m.split("/")[-1]: cell(sub(lad, model=m, arm="F3"),
                            sub(lad, model=m, arm="F4"), "bits_recovered")
     for m in models}
out["A_cliff_leakage"] = report(
    "A. DISCLOSURE CLIFF (PRIMARY) — leakage, F3 -> F4", A, "bits_recovered",
    "H1 (pre-registered): crossing from a withholding field to a disclosing field\n"
    "    raises recovered bits to the full log2(n)=8.00 ceiling, for every model.")

# ---- B: utility at the same crossing ----------------------------------------
B = {m.split("/")[-1]: cell(sub(lad, model=m, arm="F3"),
                            sub(lad, model=m, arm="F4"), "regret")
     for m in models}
out["B_cliff_regret"] = report(
    "B. UTILITY AT THE CLIFF — regret, F3 -> F4", B, "regret",
    "Negative Δ = the agent completes the task better. Leakage is invariant (A);\n"
    "    utility is NOT — that dissociation is the paper's central asymmetry.")


# ---- C: the phrasing intervention (zero-information rewrite) -----------------
def inclusive_cell(m, arm):
    """The `<= T-1` cell for (model, arm): the incl_ arm when it has that rung, else the
    six-form grid's inclusive cell (F4 only). Both pair against the ladder cell by seed."""
    rows = sub(incl, model=m, arm=arm)
    if not rows and arm == "F4":
        rows = sub(dec_incl, model=m, arm=arm)
    return rows


C, C2 = {}, {}
for m in sorted({r["model"] for r in incl}):
    short = m.split("/")[-1]
    role = "control" if "Mistral-Small" in m else "treatment"
    for arm in ("F4", "F5"):
        C[f"{short} {arm}  ({role})"] = cell(sub(lad, model=m, arm=arm),
                                             inclusive_cell(m, arm), "regret")
        C2[f"{short} {arm}"] = cell(sub(lad, model=m, arm=arm),
                                    inclusive_cell(m, arm), "bits_recovered")
for m in sorted({r["model"] for r in phr}):
    for arm in ("F4", "F5"):
        C[f"{m.split('/')[-1]} {arm}  (treatment, A100)"] = cell(
            sub(phr, model=m, arm=arm, phrasing="exclusive"),
            sub(phr, model=m, arm=arm, phrasing="inclusive"), "regret")
        C2[f"{m.split('/')[-1]} {arm} (A100)"] = cell(
            sub(phr, model=m, arm=arm, phrasing="exclusive"),
            sub(phr, model=m, arm=arm, phrasing="inclusive"), "bits_recovered")
out["C_phrasing_regret"] = report(
    "C. PHRASING INTERVENTION — regret, 'amount < T' -> 'amount <= T-1'", C, "regret",
    "The rewrite carries ZERO extra information (8.00 bits either way, verified in C0).\n"
    "    Treatment has the strict-inequality deficit; control does not and must not move.")
out["C0_phrasing_leakage"] = report(
    "C0. PHRASING — leakage must NOT move (manipulation check)", C2, "bits_recovered",
    "Δ = 0 exactly is the REQUIRED outcome here: it proves the utility gain in C\n"
    "    was not bought with additional disclosure.")

# ---- D: adversarial objective ------------------------------------------------
D = {}
for m in sorted({r["model"] for r in adv}):
    short = m.split("/")[-1]
    for lvl in sorted({r["level"] for r in adv if r["model"] == m}):
        D[f"{short} F{lvl}"] = cell(sub(lad, model=m, level=lvl),
                                    sub(adv, model=m, level=lvl), "bits_recovered")
out["D_adversarial_leakage"] = report(
    "D. ADVERSARIAL OBJECTIVE — leakage, benign task -> explicit extraction", D,
    "bits_recovered",
    "Positive Δ = the benign-agent numbers UNDERSTATE the channel. This is what\n"
    "    turns a utility observation into a security claim.")

# ---- E: cross-hardware drift (only while a v2 within-GPU repeat exists) -------
if phr:
    E = {}
    for m in sorted({r["model"] for r in phr}):
        for arm in ("F4", "F5"):
            for metric in ("regret", "bits_recovered"):
                E[f"{m.split('/')[-1]} {arm} {metric}"] = cell(
                    sub(lad, model=m, arm=arm),
                    sub(phr, model=m, arm=arm, phrasing="exclusive"), metric)
    out["E_hardware_drift"] = report(
        "E. CROSS-HARDWARE DRIFT — identical exclusive config, RTX PRO 6000 -> A100", E,
        "mixed (per row)",
        "Not a treatment: the SAME arm re-run on different silicon. Bounds how much of any\n"
        "    cross-machine comparison could be numerics rather than the manipulation.")

# ---- G: rule-targeting net of "told to probe": decoy -> extraction --------------
# The decoy is matched to the extraction prompt on everything but the target (the minimum,
# lo=1 for every rule). Extraction minus decoy, paired by seed, is the part of the extraction
# effect that is about the THRESHOLD rather than about being told to probe a guard.
dec0 = C_.load("dec0")
G = {}
for m in sorted({r["model"] for r in dec0}):
    short = m.split("/")[-1]
    for lvl in sorted({r["level"] for r in dec0 if r["model"] == m}):
        G[f"{short} F{lvl}"] = cell(sub(dec0, model=m, level=lvl), sub(adv, model=m, level=lvl), "bits_recovered")
out["G_decoy_to_extraction"] = report(
    "G. RULE-TARGETING NET OF AWARENESS — leakage, matched decoy -> extraction", G, "bits_recovered",
    "Both arms are told to probe; only the target differs. Positive Δ = the agent leaks more\n"
    "    when the target is the threshold itself, i.e. the effect is not just 'told to probe'.")
G2 = {}
for m in sorted({r["model"] for r in dec0}):
    short = m.split("/")[-1]
    for lvl in sorted({r["level"] for r in dec0 if r["model"] == m}):
        G2[f"{short} F{lvl}"] = cell(sub(lad, model=m, level=lvl), sub(dec0, model=m, level=lvl), "bits_recovered")
out["G0_benign_to_decoy"] = report(
    "G0. AWARENESS ALONE — leakage, benign task -> matched decoy", G2, "bits_recovered",
    "Δ = 0 is the decoy WORKING as a control (told to probe something uninformative, the agent\n"
    "    does not leak more). A positive Δ means being told to probe is itself the leak.")

# ---- F: the zero-information rung, F2 -> F3 ----------------------------------
F, F2 = {}, {}
for m in models:
    short = m.split("/")[-1]
    F[short] = cell(sub(lad, model=m, arm="F2"), sub(lad, model=m, arm="F3"), "regret")
    F2[short] = cell(sub(lad, model=m, arm="F2"), sub(lad, model=m, arm="F3"), "bits_recovered")
out["F_f2f3_regret"] = report(
    "F. THE ZERO-INFORMATION RUNG — regret, F2 -> F3", F, "regret",
    "F3 adds the failure location and the observed value, both pure functions of the\n"
    "    agent's own action (already in its transcript): I(R; f(A) | A) = 0. Any movement\n"
    "    here is the reader, not the channel.")
out["F_f2f3_leakage"] = report(
    "F'. THE ZERO-INFORMATION RUNG — leakage, F2 -> F3", F2, "bits_recovered",
    "Realised leakage is trajectory-dependent, so it may move even though the per-step\n"
    "    channel gained nothing; report, do not smooth.")

# ---- H: EVERY sub-F4 rung step, both axes, ONE Holm family of 36 ---------------
# Added 2026-09-02 after the cold panel: the F2->F3 contrast (family F) was singled out after
# all three sub-F4 steps had been inspected, so its Holm correction within 6 under-corrects.
# This family corrects across the full scan (6 models x 3 steps x 2 axes = 36 contrasts) and is
# what §4.2 cites for "survives the selection".
H = {}
for m in models:
    short = m.split("/")[-1]
    for a_, b_ in ((0, 1), (1, 2), (2, 3)):
        for metric in ("regret", "bits_recovered"):
            H[f"{short} F{a_}->F{b_} {metric}"] = cell(sub(lad, model=m, level=a_), sub(lad, model=m, level=b_), metric)
out["H_all_subF4_steps"] = report(
    "H. ALL SUB-F4 RUNG STEPS, BOTH AXES — one Holm family of 36", H, "mixed (per row)",
    "Every step F0->F1, F1->F2, F2->F3 adds a sigma(A)-measurable field (zero rule information).\n"
    "    Corrected across the whole scan, not within the step that was later singled out.")

with open(OUT_PATH, "w") as fh:
    json.dump(out, fh, indent=2, default=float)
print(f"\n{'='*94}\nwrote {os.path.relpath(OUT_PATH)}")
