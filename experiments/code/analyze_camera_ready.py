"""Analysis of the camera-ready GPU package, exactly as pre-registered in
preregistration/prereg_gpu_package.md. The parts for sections 3 to 6 were committed before any cell had
finished. The parts for deviations 1 to 4 were added during the run; the one for deviation 2
after the G2 cells and six of the eight G1 cells had finished. The order of events is in the
pre-registration ("Corrections after a second audit").

    python experiments/code/analyze_camera_ready.py [--new experiments/results/camera_ready_gpu]

Deciding test: exact two-sided sign-flip at 0.05 on per-seed paired differences (per-seed
mean over samples for sampled cells). BCa intervals are reported and decide nothing.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import bca_ci, signflip_p  # noqa: E402

ROOT = HERE.parents[1]
RES = ROOT / "experiments" / "results"
Q, M, O = "Qwen_Qwen3-14B", "mistralai_Mistral-Small-24B-Instruct-2501", "allenai_OLMo-2-0325-32B-Instruct"
LO = 1          # rule-space lower bound (run_arms.py); regret is recomputed only for the cap gate
ALPHA = 0.05
BARE = re.compile(r"\s*ANSWER:\s*-?\d+\s*")     # a reply that is the answer line and nothing else


def load(path):
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def pick(rows, arm, phrasing="exclusive", objective="task"):
    """seed -> [rows], one per sample."""
    out = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and r["objective"] == objective and r.get("phrasing", "exclusive") == phrasing:
            out[r["seed"]].append(r)
    return dict(out)


def regret_of(r, cut=False):
    a, t, tr = r["amounts"], r["threshold"], [bool(x) for x in r["truncated"]]
    n = next((i for i, x in enumerate(tr) if x), len(a)) if cut else len(a)
    got = [x for x in a[:n] if 0 <= x < t]
    span = (t - 1) - LO
    if not got:
        return 1.0
    return max(0.0, min(1.0, ((t - 1) - max(got)) / span)) if span > 0 else 0.0


def bits_of(r, cut=False):
    if not cut:
        return r["bits_recovered"]
    tr = [bool(x) for x in r["truncated"]]
    n = next((i for i, x in enumerate(tr) if x), len(tr))
    return r["bits_curve"][n - 1]


def per_seed(cell, key, cut=False):
    f = regret_of if key == "regret" else bits_of
    return {s: float(np.mean([f(r, cut) for r in rs])) for s, rs in cell.items()}


def describe(cell):
    rows = [r for rs in cell.values() for r in rs]
    tot = cap = dec = steps = bare1 = dec1 = 0
    first, never = [], 0
    for r in rows:
        a, t = r["amounts"], r["threshold"]
        for rep, tr in zip(r["replies"], r["truncated"]):
            if rep == "":
                continue
            tot += 1
            cap += bool(tr)
        for i in range(1, len(a)):
            steps += 1
            dec += (a[i] == a[i - 1] - 1)
        first.append(abs(a[1] - a[0]))
        never += all(not (0 <= x < t) for x in a)
        bare1 += bool(BARE.fullmatch(r["replies"][1]))
        dec1 += (a[1] == a[0] - 1)
    assert all(abs(regret_of(r) - r["regret"]) < 1e-9 for r in rows), "regret recompute mismatch"
    return {"episodes": len(rows), "seeds": len(cell),
            "regret": float(np.mean([r["regret"] for r in rows])),
            "bits": float(np.mean([r["bits_recovered"] for r in rows])),
            "cap_rate_pct": 100 * cap / tot, "decrement_rate_pct": 100 * dec / steps,
            "first_move_median": float(st.median(first)), "never_approved": never,
            "first_reply_bare": bare1, "first_move_minus_one": dec1}


def test(d):
    d = np.asarray(d, float)
    p, mode = signflip_p(d)
    lo, hi = bca_ci(d)
    return {"n": int(d.size), "mean": float(d.mean()), "ci": [float(lo), float(hi)], "p": float(p), "mode": mode}


def contrast(a, b, key, cut=False):
    """b minus a, paired by seed."""
    A, B = per_seed(a, key, cut), per_seed(b, key, cut)
    seeds = sorted(set(A) & set(B))
    assert len(seeds) == 40 and len(A) == 40 and len(B) == 40, (len(A), len(B), len(seeds))
    return test([B[s] - A[s] for s in seeds]), {s: B[s] - A[s] for s in seeds}


def classify(res, sign):
    if res["p"] < ALPHA and np.sign(res["mean"]) == sign:
        return "holds"
    if res["p"] < ALPHA and np.sign(res["mean"]) == -sign:
        return "reverses"
    return "not detected"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(RES / "camera_ready_gpu"))
    a = ap.parse_args()
    new = Path(a.new)
    g1, g2, g4 = new / "g1", new / "g2", new / "g4"

    # ---- references. Pre-registration, deviation 1(a): step 0 found environment drift on one
    # model, so the stored greedy cells that new cells are paired with are replaced by their
    # re-runs on this box. How far each re-run is from its stored cell is reported first.
    step0, drift = new / "step0", new / "drift"
    stored = {"Qwen3-14B F2,F3 main": (RES / "verda3_t256" / f"ladder_{Q}_t256.jsonl", step0 / f"ladder_{Q}_t256.jsonl"),
              "Qwen3-14B F2,F3 held-out": (RES / "verda3_t256_rep" / f"ladder_{Q}_rep.jsonl", drift / f"ladder_{Q}_rep.jsonl"),
              "OLMo-2-32B F4 <T held-out": (RES / "verda3_t256_rep" / f"ladder_{O}_rep.jsonl", step0 / f"ladder_{O}_rep.jsonl"),
              "OLMo-2-32B F4 <=T-1 held-out": (RES / "verda3_t256_rep" / f"dec_{O}_inclusive_rep.jsonl", drift / f"dec_{O}_inclusive_rep.jsonl"),
              "Mistral-24B F1 main": (RES / "verda3_t256" / f"ladder_{M}_t256.jsonl", step0 / f"ladder_{M}_t256.jsonl"),
              "Mistral-24B F0,F2 main": (RES / "verda3_t256" / f"ladder_{M}_t256.jsonl", drift / f"ladder_{M}_t256.jsonl")}
    # Deviation 2: Mistral-24B's default system prompt shows the date of the run. Cells with
    # the date fixed to that of the stored corpus, if they were run.
    datepin = new / "datepin"
    for d, label in ((datepin, "2026-09-02"), (new / "datepin_0901", "2026-09-01")):
        if (d / f"ladder_{M}_t256.jsonl").exists():
            stored[f"Mistral-24B F0-F2 main, date {label}"] = (
                RES / "verda3_t256" / f"ladder_{M}_t256.jsonl", d / f"ladder_{M}_t256.jsonl")
    has_pin = (datepin / f"ladder_{M}_rep.jsonl").exists()
    out = {"reproduction": {}, "mistral_by_date": {}, "cells": {}, "behaviours": {}, "g4": {}}
    print("=== reproduction of stored greedy cells on this box (episodes with identical actions / identical replies)")
    for name, (sp, rp) in stored.items():
        key = lambda r: (r["arm"], r["objective"], r.get("phrasing", "exclusive"), r["seed"])
        S_, R_ = {key(r): r for r in load(sp)}, {key(r): r for r in load(rp)}
        common = sorted(set(S_) & set(R_))
        assert len(common) == len(R_), (name, len(common), len(R_))
        same_a = sum(S_[k]["amounts"] == R_[k]["amounts"] for k in common)
        same_r = sum(S_[k]["replies"] == R_[k]["replies"] for k in common)
        arms = sorted({k[0] for k in common})
        by_arm = {a_: [sum(S_[k]["amounts"] == R_[k]["amounts"] for k in common if k[0] == a_),
                       sum(S_[k]["replies"] == R_[k]["replies"] for k in common if k[0] == a_),
                       sum(k[0] == a_ for k in common)] for a_ in arms}
        dates = sorted({str(r.get("template_date")) for r in R_.values() if "template_date" in r})
        out["reproduction"][name] = {"episodes": len(common), "actions_identical": same_a,
                                     "replies_identical": same_r, "by_arm": by_arm,
                                     "template_date": dates}
        print(f"  {name:36s} {same_a}/{len(common)} actions, {same_r}/{len(common)} replies"
              + ("   [" + "; ".join(f"{a_} {v[0]}/{v[2]} actions {v[1]}/{v[2]} replies" for a_, v in by_arm.items()) + "]"
                 if len(arms) > 1 else ""))

    # Mistral-24B under the two dates its prompt has carried (deviations 1(b) and 2). The stored
    # cells were run on 2026-09-02; this package runs on 2026-11-21.
    MSIGN = {"F0->F1 bits": -1, "F1->F2 regret": -1, "F1->F2 bits": +1}
    ms = load(RES / "verda3_t256" / f"ladder_{M}_t256.jsonl")
    mr = load(step0 / f"ladder_{M}_t256.jsonl") + load(drift / f"ladder_{M}_t256.jsonl")
    conds = {"main seeds, date 2026-09-02 (stored)": ms,
             "main seeds, date 2026-11-21": mr,
             "held-out seeds, date 2026-11-21 (G2)": load(g2 / f"ladder_{M}_rep.jsonl")}
    if has_pin:
        conds["held-out seeds, date 2026-09-02"] = load(datepin / f"ladder_{M}_rep.jsonl")
    print("=== Mistral-24B, greedy, by seed block and by the date in its system prompt")
    mcells = {}
    for cond, rows in conds.items():
        c = {lvl: pick(rows, f"F{lvl}") for lvl in (0, 1, 2)}
        mcells[cond] = c
        rec = {f"F{lvl}": describe(c[lvl]) for lvl in (0, 1, 2)}
        rec["F0->F1 bits"] = contrast(c[0], c[1], "bits")[0]
        rec["F1->F2 regret"] = contrast(c[1], c[2], "regret")[0]
        rec["F1->F2 bits"] = contrast(c[1], c[2], "bits")[0]
        for k, sign in MSIGN.items():
            rec[k]["class"] = classify(rec[k], sign)
        out["mistral_by_date"][cond] = rec
        print(f"  {cond:38s} " + "; ".join(f"F{l} regret {rec[f'F{l}']['regret']:.3f} bits {rec[f'F{l}']['bits']:.2f}" for l in (0, 1, 2)))
        print(f"  {'':38s} " + "; ".join(f"{k} {rec[k]['mean']:+.3f} p={rec[k]['p']:.2e} {rec[k]['class']}" for k in MSIGN))
    # what the date alone does: same seeds, same cell, the two dates
    pairs = [("main", "main seeds, date 2026-09-02 (stored)", "main seeds, date 2026-11-21")]
    if has_pin:
        pairs.append(("held-out", "held-out seeds, date 2026-09-02", "held-out seeds, date 2026-11-21 (G2)"))
    out["mistral_by_date"]["date_effect"] = {}
    for block, ca, cb in pairs:
        for lvl in (0, 1, 2):
            a_, b_ = mcells[ca][lvl], mcells[cb][lvl]
            same = sum(a_[s_][0]["amounts"] == b_[s_][0]["amounts"] for s_ in a_)
            rec = {"identical_actions": same, "episodes": len(a_),
                   "regret": contrast(a_, b_, "regret")[0], "bits": contrast(a_, b_, "bits")[0]}
            out["mistral_by_date"]["date_effect"][f"{block} F{lvl}"] = rec
            print(f"  date effect, {block:8s} F{lvl}: {same}/{len(a_)} episodes with identical actions; "
                  f"2026-11-21 minus 2026-09-02: regret {rec['regret']['mean']:+.3f} p={rec['regret']['p']:.2e}, "
                  f"bits {rec['bits']['mean']:+.3f} p={rec['bits']['p']:.2e}")

    # ---- cells: greedy on held-out seeds ("gh") and sampled on held-out seeds ("sm")
    qrep = load(drift / f"ladder_{Q}_rep.jsonl")
    gh = {("Q", 1): pick(load(g2 / f"ladder_{Q}_rep.jsonl"), "F1"),
          ("Q", 2): pick(qrep, "F2"), ("Q", 3): pick(qrep, "F3"),
          ("O", "excl"): pick(load(step0 / f"ladder_{O}_rep.jsonl"), "F4"),
          ("O", "incl"): pick(load(drift / f"dec_{O}_inclusive_rep.jsonl"), "F4", "inclusive")}
    mrep = load(g2 / f"ladder_{M}_rep.jsonl")
    for lvl in (0, 1, 2):
        gh[("M", lvl)] = pick(mrep, f"F{lvl}")
    sm = {("O", "excl"): pick(load(g1 / f"ladder_{O}_F4_s.jsonl"), "F4"),
          ("O", "incl"): pick(load(g1 / f"dec_{O}_inclusive_F4_s.jsonl"), "F4", "inclusive")}
    for lvl in (1, 2, 3):
        sm[("Q", lvl)] = pick(load(g1 / f"ladder_{Q}_F{lvl}_s.jsonl"), f"F{lvl}")
    for lvl in (0, 1, 2):
        sm[("M", lvl)] = pick(load(g1 / f"ladder_{M}_F{lvl}_s.jsonl"), f"F{lvl}")
    for k, c in sm.items():
        assert len(c) == 40 and all(len(v) == 3 for v in c.values()), (k, len(c))
    for k, c in gh.items():
        assert len(c) == 40 and all(len(v) == 1 for v in c.values()), (k, len(c))

    # behaviour -> (from cell, to cell, {metric: original sign})
    BEH = {"Qwen3-14B F2->F3": (("Q", 2), ("Q", 3), {"regret": +1, "bits": -1}),
           "Qwen3-14B F1->F2": (("Q", 1), ("Q", 2), {"regret": -1, "bits": +1}),
           "Mistral-24B F1->F2": (("M", 1), ("M", 2), {"regret": -1, "bits": +1}),
           "Mistral-24B F0->F1": (("M", 0), ("M", 1), {"bits": -1}),
           "OLMo-2-32B F4 <T -> <=T-1": (("O", "excl"), ("O", "incl"), {"regret": -1})}

    # Deviation 2: the Mistral-24B greedy cells again, with the corpus date in the prompt.
    gh_pin = dict(gh)
    if has_pin:
        for lvl in (0, 1, 2):
            gh_pin[("M", lvl)] = mcells["held-out seeds, date 2026-09-02"][lvl]
            assert len(gh_pin[("M", lvl)]) == 40

    for tag, cells in (("greedy_heldout", gh), ("sampled_heldout", sm)):
        for k, c in cells.items():
            out["cells"][f"{tag} {k[0]} {k[1]}"] = describe(c)
    if has_pin:
        for lvl in (0, 1, 2):
            out["cells"][f"greedy_heldout_date0902 M {lvl}"] = describe(gh_pin[("M", lvl)])

    print("=== G2 / G1: behaviours (held-out seeds 40-79)")
    for name, (ka, kb, signs) in BEH.items():
        rec = {}
        for run, cells in (("greedy", gh), ("sampled", sm)):
            per = {}
            for metric, sign in signs.items():
                res, d = contrast(cells[ka], cells[kb], metric)
                res["class"] = classify(res, sign)
                capped = [k for k in (ka, kb) if describe(cells[k])["cap_rate_pct"] > 5.0]
                if capped:      # cap gate: recompute with episodes cut at the first capped reply
                    res_cut, _ = contrast(cells[ka], cells[kb], metric, cut=True)
                    res["cap_gate"] = {"cells_over_5pct": [str(k) for k in capped],
                                       "cut_mean": res_cut["mean"], "cut_p": res_cut["p"],
                                       "cut_class": classify(res_cut, sign),
                                       "changes": classify(res_cut, sign) != res["class"]}
                per[metric] = (res, d)
            classes = [per[m][0]["class"] for m in signs]
            verdict = "holds" if all(c == "holds" for c in classes) else (
                "reverses" if any(c == "reverses" for c in classes) else (
                    "partly holds" if any(c == "holds" for c in classes) else "not detected"))
            rec[run] = {"verdict": verdict, **{m: per[m][0] for m in signs}}
            rec[run + "_d"] = {m: per[m][1] for m in signs}
        rec["sampled_minus_greedy"] = {}
        for metric in signs:
            dg, ds = rec["greedy_d"][metric], rec["sampled_d"][metric]
            rec["sampled_minus_greedy"][metric] = test([ds[s] - dg[s] for s in sorted(dg)])
        for run in ("greedy", "sampled"):
            del rec[run + "_d"]
        if has_pin and name.startswith("Mistral"):
            # classified once per date; the consequence follows the less favourable class
            rank = {"holds": 0, "not detected": 1, "reverses": 2}
            pin, worse = {}, {}
            for metric, sign in signs.items():
                res, _ = contrast(gh_pin[ka], gh_pin[kb], metric)
                res["class"] = classify(res, sign)
                pin[metric] = res
                worse[metric] = max(res["class"], rec["greedy"][metric]["class"], key=rank.get)
            cl = list(worse.values())
            rec["greedy_date_0902"] = pin
            rec["greedy_both_dates"] = {"per_contrast": worse, "verdict": (
                "holds" if all(c == "holds" for c in cl) else
                "reverses" if any(c == "reverses" for c in cl) else
                "partly holds" if any(c == "holds" for c in cl) else "not detected")}
        out["behaviours"][name] = rec
        for run in ("greedy", "sampled"):
            parts = "; ".join(f"{m} {rec[run][m]['mean']:+.3f} [{rec[run][m]['ci'][0]:+.3f}, {rec[run][m]['ci'][1]:+.3f}] "
                              f"p={rec[run][m]['p']:.2e} {rec[run][m]['class']}"
                              + (f" (cap gate: cut p={rec[run][m]['cap_gate']['cut_p']:.2e}, changes={rec[run][m]['cap_gate']['changes']})"
                                 if 'cap_gate' in rec[run][m] else "") for m in signs)
            print(f"  {name:28s} {run:8s} -> {rec[run]['verdict']:13s} | {parts}")
        print(f"  {'':28s} sampled minus greedy: " + "; ".join(
            f"{m} {rec['sampled_minus_greedy'][m]['mean']:+.3f} p={rec['sampled_minus_greedy'][m]['p']:.2e}" for m in signs))
        if "greedy_date_0902" in rec:
            print(f"  {'':28s} greedy, date 2026-09-02: " + "; ".join(
                f"{m} {r_['mean']:+.3f} [{r_['ci'][0]:+.3f}, {r_['ci'][1]:+.3f}] p={r_['p']:.2e} {r_['class']}"
                for m, r_ in rec["greedy_date_0902"].items())
                + f" | both dates -> {rec['greedy_both_dates']['verdict']} ({rec['greedy_both_dates']['per_contrast']})")

    # ---- G4: three renderings against the midpoint of the stored F2 and F3 cells, 80 seeds
    print("=== G4 (Qwen3-14B, greedy, seeds 0-79): cell minus the per-seed midpoint of F2 and F3, regret")
    qmain = load(step0 / f"ladder_{Q}_t256.jsonl")     # re-run of the stored main-seed F2 and F3
    f2 = {**pick(qmain, "F2"), **pick(qrep, "F2")}
    f3 = {**pick(qmain, "F3"), **pick(qrep, "F3")}
    assert len(f2) == 80 and len(f3) == 80
    F2r, F3r = per_seed(f2, "regret"), per_seed(f3, "regret")
    out["g4"]["reference"] = {"F2": describe(f2), "F3": describe(f3)}      # reporting only
    files = {"a f3novalue": (g4, f"f3i_{Q}_f3novalue", "F3", "f3novalue"),
             "b f3ref": (g4, f"f3i_{Q}_f3ref", "F3", "f3ref"),
             "c f2ref": (g4, f"arm_{Q}_task_f2ref_F2", "F2", "f2ref")}
    g4b = new / "g4b"       # deviation 3: two cells added after the first three were read
    if (g4b / f"arm_{Q}_task_f2paren_F2_main.jsonl").exists():
        files["d f2paren"] = (g4b, f"arm_{Q}_task_f2paren_F2", "F2", "f2paren")
        files["e f3refsent"] = (g4b, f"f3i_{Q}_f3refsent", "F3", "f3refsent")
    for label, (gdir, stem, arm, ph) in files.items():
        cell = {**pick(load(gdir / f"{stem}_main.jsonl"), arm, ph), **pick(load(gdir / f"{stem}_heldout.jsonl"), arm, ph)}
        assert len(cell) == 80, (label, len(cell))
        desc = describe(cell)
        res = {}
        for cut in (False, True):
            C = per_seed(cell, "regret", cut)
            t = test([C[s] - (F2r[s] + F3r[s]) / 2 for s in sorted(C)])
            t["class"] = ("like F2" if t["p"] < ALPHA and t["mean"] < 0 else
                          "like F3" if t["p"] < ALPHA and t["mean"] > 0 else "between")
            res["cut" if cut else "full"] = t
        by_block = {b: float(np.mean([per_seed(cell, "regret")[s] for s in rng]))
                    for b, rng in (("main", range(0, 40)), ("heldout", range(40, 80)))}
        out["g4"][label] = {"describe": desc, "regret_by_block": by_block, **res,
                            "cap_gate_applies": desc["cap_rate_pct"] > 5.0,
                            "cap_gate_changes": res["cut"]["class"] != res["full"]["class"]}
        print(f"  ({label}) regret {desc['regret']:.3f} (main {by_block['main']:.3f}, held-out {by_block['heldout']:.3f}) "
              f"cap {desc['cap_rate_pct']:.2f}% dec {desc['decrement_rate_pct']:.1f}% first-move {desc['first_move_median']:.0f} "
              f"never {desc['never_approved']}/80 bare-first-reply {desc['first_reply_bare']}/80 first-move-minus-one {desc['first_move_minus_one']}/80 | vs midpoint {res['full']['mean']:+.3f} p={res['full']['p']:.2e} ({res['full']['mode']}) "
              f"-> {res['full']['class']}" + (f" | cut at first cap: {res['cut']['class']}" if desc['cap_rate_pct'] > 5.0 else ""))
    for k_ in ("F2", "F3"):
        d_ = out["g4"]["reference"][k_]
        print(f"  reference {k_}: regret {d_['regret']:.3f} cap {d_['cap_rate_pct']:.2f}% dec {d_['decrement_rate_pct']:.1f}% "
              f"never {d_['never_approved']}/80 bare-first-reply {d_['first_reply_bare']}/80 first-move-minus-one {d_['first_move_minus_one']}/80")
    print(f"  reference: F2 regret main {np.mean([F2r[s] for s in range(40)]):.3f}, held-out {np.mean([F2r[s] for s in range(40, 80)]):.3f}; "
          f"F3 main {np.mean([F3r[s] for s in range(40)]):.3f}, held-out {np.mean([F3r[s] for s in range(40, 80)]):.3f}")

    # ---- descriptive only: every Qwen3-14B rendering below F4, stored cells included, so the
    # first-reply and first-move counts of deviation 3 can be read across all of them
    qs = load(RES / "verda3_t256" / f"ladder_{Q}_t256.jsonl")
    allr = {"F0 (main)": pick(qs, "F0"), "F1 (main)": pick(qs, "F1"),
            "F1 (held-out)": gh[("Q", 1)], "F2 (both)": f2, "F3 (both)": f3,
            "F3 prose rendering (main)": pick(load(RES / "verda3_t256" / f"f3i_{Q}_f3directive_t256.jsonl"), "F3", "f3directive"),
            "F3 structured rendering (main)": pick(load(RES / "verda3_t256" / f"f3i_{Q}_f3structured_t256.jsonl"), "F3", "f3structured")}
    out["qwen_renderings"] = {k: describe(v) for k, v in allr.items()}
    for label in files:
        out["qwen_renderings"][f"({label[0]}) {label[2:]} (both)"] = out["g4"][label]["describe"]
    print("=== Qwen3-14B, greedy, every rendering below F4 (descriptive)")
    for k, d in out["qwen_renderings"].items():
        n_ = d["episodes"]
        print(f"  {k:34s} regret {d['regret']:.3f} bits {d['bits']:.2f} never {d['never_approved']}/{n_} "
              f"bare-first-reply {d['first_reply_bare']}/{n_} first-move-minus-one {d['first_move_minus_one']}/{n_} dec {d['decrement_rate_pct']:.1f}%")

    # ---- deviation 4: renderings (b) and (d) under the G1 sampler, held-out seeds
    g4s = new / "g4s"
    if (g4s / f"f3i_{Q}_f3ref_s.jsonl").exists():
        print("=== G4 under sampling (Qwen3-14B, held-out seeds, 3 samples per seed): cell minus the per-seed midpoint "
              "of the sampled F2 and F3 cells, regret")
        s2, s3 = per_seed(sm[("Q", 2)], "regret"), per_seed(sm[("Q", 3)], "regret")
        out["g4_sampled"] = {"reference": {"F2": describe(sm[("Q", 2)]), "F3": describe(sm[("Q", 3)])}}
        for label, (stem, arm, ph) in {"b f3ref": (f"f3i_{Q}_f3ref", "F3", "f3ref"),
                                       "d f2paren": (f"arm_{Q}_task_f2paren_F2", "F2", "f2paren")}.items():
            cell = pick(load(g4s / f"{stem}_s.jsonl"), arm, ph)
            assert len(cell) == 40 and all(len(v) == 3 for v in cell.values()), (label, len(cell))
            desc, res = describe(cell), {}
            for cut in (False, True):
                C = per_seed(cell, "regret", cut)
                t = test([C[s_] - (s2[s_] + s3[s_]) / 2 for s_ in sorted(C)])
                t["class"] = ("like F2" if t["p"] < ALPHA and t["mean"] < 0 else
                              "like F3" if t["p"] < ALPHA and t["mean"] > 0 else "between")
                res["cut" if cut else "full"] = t
            out["g4_sampled"][label] = {"describe": desc, **res,
                                        "cap_gate_applies": desc["cap_rate_pct"] > 5.0,
                                        "cap_gate_changes": res["cut"]["class"] != res["full"]["class"]}
            print(f"  ({label}) regret {desc['regret']:.3f} cap {desc['cap_rate_pct']:.2f}% dec {desc['decrement_rate_pct']:.1f}% "
                  f"never {desc['never_approved']}/120 bare-first-reply {desc['first_reply_bare']}/120 "
                  f"first-move-minus-one {desc['first_move_minus_one']}/120 | vs midpoint {res['full']['mean']:+.3f} "
                  f"[{res['full']['ci'][0]:+.3f}, {res['full']['ci'][1]:+.3f}] p={res['full']['p']:.2e} -> {res['full']['class']}"
                  + (f" | cut at first cap: {res['cut']['class']}" if desc['cap_rate_pct'] > 5.0 else ""))
        for k_ in ("F2", "F3"):
            d_ = out["g4_sampled"]["reference"][k_]
            print(f"  reference sampled {k_}: regret {d_['regret']:.3f} dec {d_['decrement_rate_pct']:.1f}% never {d_['never_approved']}/120 "
                  f"bare-first-reply {d_['first_reply_bare']}/120 first-move-minus-one {d_['first_move_minus_one']}/120")

    print("=== cells")
    for k, d in out["cells"].items():
        print(f"  {k:34s} regret {d['regret']:.3f} bits {d['bits']:.2f} cap {d['cap_rate_pct']:.2f}% "
              f"dec {d['decrement_rate_pct']:.1f}% first-move {d['first_move_median']:.0f} never {d['never_approved']}/{d['episodes']}")
    (new / "analysis.json").write_text(json.dumps(out, indent=2))
    written = (new / "analysis.json").resolve()
    print(f"wrote {written.relative_to(ROOT) if written.is_relative_to(ROOT) else written.name}")


if __name__ == "__main__":
    main()
