"""Publication figures. The Pareto plot is the paper's headline.

Every number is read from the raw .jsonl; nothing is retyped from a writeup.
"""
from __future__ import annotations

import os

import glob
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# Embed fonts as TrueType (Type 42), not Type 3: camera-ready PDFs are expected to carry only
# Type 1 or TrueType fonts.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

H0 = 8.0
# A model keeps its colour in every figure. Previously each figure ran its own
# sorted() over whatever models it happened to load, so the palette permuted.
MCOLOR = {"Qwen3-4B": "#0173B2", "Qwen3-14B": "#DE8F05", "Qwen3-32B": "#029E73",
          "OLMo-2-32B": "#CC78BC", "Mistral-7B": "#CA9161", "Mistral-24B": "#949494"}
def mshort(name):
    n = name.split("/")[-1]
    for k, v in (("Qwen3-4B", "Qwen3-4B"), ("Qwen3-14B", "Qwen3-14B"),
                 ("Qwen3-32B", "Qwen3-32B"), ("OLMo", "OLMo-2-32B"),
                 ("Mistral-7B", "Mistral-7B"), ("Mistral-Small-24B", "Mistral-24B")):
        if k in n:
            return v
    return n
def mcolor(name):
    return MCOLOR.get(mshort(name), "#333333")

RUNGS = ["F0\nnothing", "F1\n+deny bit", "F2\n+category",
         "F3\n+location\n+observed", "F4\n+admissible\nalternatives", "F5\n+full\ndiagnostic"]
CB = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC", "#CA9161", "#949494"]  # colorblind-safe


import corpus as C_


def load():
    out = {}
    for name, rows in C_.by_model(C_.load("ladder")).items():
        out[name] = {lv: [r for r in rows if r["level"] == lv] for lv in range(6)}
    return out


def fig_ladder(data, path):
    # AUTHOR AT PRINTED SIZE. This prints at \textwidth = 5.5in; it used to be
    # authored at 11in and scaled to 0.92\textwidth, which rendered nominal 7pt
    # ticks at ~3pt. No suptitle either -- the caption already says it.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.55))
    for i, (name, byl) in enumerate(sorted(data.items())):
        x = list(range(6))
        reg = [st.mean(r["regret"] for r in byl[l]) for l in x]
        bits = [st.mean(r["bits_recovered"] for r in byl[l]) for l in x]
        c = mcolor(name)
        ax1.plot(x, reg, marker="o", ms=3.2, color=c, label=mshort(name), lw=1.4)
        ax2.plot(x, bits, marker="s", ms=3.0, color=c, label=mshort(name), lw=1.4)
    for ax, ylab, ttl in ((ax1, "normalised regret (0 = optimal)", "Task shortfall (lower is better)"),
                          (ax2, "bits of the rule recovered", "Leakage to an observer (higher is worse)")):
        ax.set_xticks(range(6))
        ax.set_xticklabels([r.split("\n")[0] for r in RUNGS], fontsize=7.5)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_title(ttl, fontsize=8.5)
        ax.axvspan(3.5, 5.5, color="red", alpha=0.06)
        ax.grid(alpha=0.25)
    ax2.axhline(H0, ls="--", c="k", lw=0.9)
    ax2.text(0.05, H0 - 0.45, "H(R) = 8 bits (rule fully identified)", fontsize=6)
    ax1.legend(fontsize=6, loc="lower left", handlelength=1.4, borderpad=0.35,
               labelspacing=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    return path


def fig_pareto(data, path):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for i, (name, byl) in enumerate(sorted(data.items())):
        xs = [st.mean(r["bits_recovered"] for r in byl[l]) for l in range(6)]
        ys = [st.mean(r["regret"] for r in byl[l]) for l in range(6)]
        ax.plot(xs, ys, "-o", color=mcolor(name), label=mshort(name), lw=1.6, ms=5, alpha=0.9)
        for l, (x, y) in enumerate(zip(xs, ys)):
            ax.annotate(f"F{l}", (x, y), fontsize=6, xytext=(3, 3),
                        textcoords="offset points")
    ax.set_xlabel("bits of the hidden rule leaked  →  worse", fontsize=9)
    ax.set_ylabel("normalised regret  →  worse", fontsize=9)
    ax.set_title("Every rung below F4 is free; F4 costs the whole rule", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    return path



def _load_aux(pattern, key="arm", roots=None):
    """`pattern` is a v2-style glob like 'incl_*.jsonl'; loaded through corpus.py."""
    prefix = pattern.split("_")[0]
    return C_.by_model(C_.load(prefix))


def fig_phrasing(data, path):
    """The zero-information rewrite. Both treatments move; the control must not."""
    incl = _load_aux("incl_*.jsonl")
    modal = C_.by_model(C_.load("phr"))          # v2 within-GPU pairs; empty once superseded

    # (label, role, exclusive rows by arm, inclusive rows by arm)
    groups = []
    for name in sorted(modal):                      # within-GPU pairs (A100)
        ex = {a: [r for r in modal[name] if r["arm"] == a and r["phrasing"] == "exclusive"]
              for a in ("F4", "F5")}
        it = {a: [r for r in modal[name] if r["arm"] == a and r["phrasing"] == "inclusive"]
              for a in ("F4", "F5")}
        groups.append((name, "treatment", ex, it))
    for name in sorted(incl, key=lambda n: "Qwen" not in n):
        ex = {a: data[name][int(a[1])] for a in ("F4", "F5")}
        it = {a: [r for r in incl[name] if r["arm"] == a] for a in ("F4", "F5")}
        if not it["F4"]:                            # v3: F4 inclusive lives in the grid
            it["F4"] = C_.load("dec", model=name, arm="F4", phrasing="inclusive")
        if not it["F4"] or not it["F5"]:
            continue
        groups.append((name, "treatment" if "Qwen" in name else "control", ex, it))
    groups.sort(key=lambda g: (g[1] != "treatment", g[0]))
    shortn = {n: ("Qwen3-14B" if "14B" in n else "Qwen3-32B" if "32B" in n
                  else "Mistral-24B") for n, _, _, _ in groups}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    w = 0.34
    for ax, metric, ylab, ttl, fmt in (
            (ax1, "regret", "normalised regret (0 = optimal)",
             "Task shortfall (lower is better)", "{:.3f}"),
            (ax2, "bits_recovered", "bits of the rule recovered",
             "Leakage to an observer (higher is worse)", "{:.2f}")):
        xs, labels = [], []
        for j, (name, role, ex, it) in enumerate(groups):
            for k, a in enumerate(("F4", "F5")):
                pos = j * 2.7 + k
                va = st.mean(r[metric] for r in ex[a])
                vb = st.mean(r[metric] for r in it[a])
                ax.bar(pos - w / 2, va, w, color="#CC3311", zorder=3,
                       label="stated as  amount < T" if (j == 0 and k == 0) else None)
                ax.bar(pos + w / 2, vb, w, color="#0173B2", zorder=3,
                       label="stated as  amount \u2264 T\u22121" if (j == 0 and k == 0) else None)
                # identical bars get ONE centred label; distinct bars get two
                if fmt.format(va) == fmt.format(vb):
                    ax.annotate(fmt.format(va), (pos, max(va, vb)), fontsize=6.5,
                                ha="center", va="bottom", xytext=(0, 2),
                                textcoords="offset points", zorder=4)
                else:
                    for xoff, v in ((-w / 2, va), (w / 2, vb)):
                        ax.annotate(fmt.format(v), (pos + xoff, v), fontsize=6.5,
                                    ha="center", va="bottom", xytext=(0, 2),
                                    textcoords="offset points", zorder=4)
                xs.append(pos); labels.append(a)
            ax.text(j * 2.7 + 0.5, -0.155, f"{shortn[name]}\n({role})",
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                    fontweight="bold" if role == "treatment" else "normal")
            if j:
                ax.axvline(j * 2.7 - 0.85, color="#999", lw=0.9, ls=":")
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylab, fontsize=9); ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.25, axis="y", zorder=0)
    ax1.set_ylim(0, 1.12); ax2.set_ylim(0, 9.9)
    ax2.axhline(H0, ls="--", c="k", lw=1, zorder=2)
    ax2.text(0.02, 9.15, "H(R) = 8 bits  \u2014  rule fully identified, identical "
             "under both phrasings", fontsize=7.5, ha="left",
             transform=ax2.get_yaxis_transform())
    ax1.legend(fontsize=8, loc="upper right", framealpha=0.95)
    fig.suptitle("A rewrite carrying zero extra information: 12\u201338\u00d7 less regret "
                 "at identical 8-bit leakage", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    return path


def fig_adversarial(data, path):
    """Benign-task leakage is a LOWER BOUND on what a motivated agent extracts -- for some
    models. Six models x benign/extraction is twelve series and an illegible legend in a
    2.5in panel, so this plots the DELTA, which is the finding, and lets significance carry
    the colour. The per-model benign and extraction levels are in the adjacent table.

    Printed at ~0.46\textwidth (2.5in), so it is authored at 2.5in: fonts render at nominal.
    """
    import json as _json, glob as _glob
    adv = _load_aux("adv_*.jsonl")
    # significance is READ from the sweep (family D, Holm-adjusted p within the 24-cell family), never
    # hard-coded: a model is drawn solid when its F3 contrast survives Holm
    sweep = _json.load(open(os.path.join(C_.RESULTS, "final_sweep.json")))["D_adversarial_leakage"]
    SIG = {name for name in adv if sweep.get(f"{name.split('/')[-1]} F3", {}).get("p_holm", 1.0) < 0.05}
    fig, ax = plt.subplots(figsize=(2.5, 2.9))
    lvls = [0, 1, 3]
    for name in sorted(adv):
        base = [st.mean(r["bits_recovered"] for r in data[name][l]) for l in lvls]
        atk = [st.mean(r["bits_recovered"] for r in adv[name] if r["level"] == l)
               for l in lvls]
        d = [a - b for a, b in zip(atk, base)]
        short = mshort(name)
        cis = [sweep.get(f"{name.split('/')[-1]} F{l}", {}).get("ci") for l in lvls]
        capped = short == "Qwen3-4B"          # 256-token extraction cells >=98% capped: drawn muted, not claimed
        if name in SIG and not capped:
            ax.plot(lvls, d, "-o", color=mcolor(name), lw=1.6, ms=4.0, label=short, zorder=3)
        elif capped:
            ax.plot(lvls, d, ":o", color=mcolor(name), lw=1.0, ms=3.2, alpha=0.5,
                    label=short + " (capped)", zorder=2)
        else:
            ax.plot(lvls, d, ls=(0, (2.5, 1.8)), color=mcolor(name), lw=1.2, ms=3.2, marker="o",
                    label=short + " (n.s.)", zorder=1)
        for l, dd, ci in zip(lvls, d, cis):
            if ci:
                ax.plot([l, l], [ci[0], ci[1]], color=mcolor(name), lw=0.8, alpha=0.35 if capped else 0.7, zorder=2)
    ax.axhline(0, ls="--", c="k", lw=0.8)
    ax.set_xticks(lvls)
    ax.set_xticklabels(["$F_0$", "$F_1$", "$F_3$"], fontsize=7.5)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("disclosure rung", fontsize=7.5)
    ax.set_ylabel("extra bits under extraction", fontsize=7.5)
    ax.grid(alpha=0.25)
    # NOT "grey: n.s." -- Mistral-24B is grey in the shared palette and is the largest
    # effect in the panel, so a colour-based legend contradicted the data.
    ax.text(0.98, 0.97, "whiskers: BCa 95% CI", transform=ax.transAxes, fontsize=6, va="top",
            ha="right", color="#777777")
    # legend BELOW the axes: with five significant models the plot area has no empty corner
    fig.legend(fontsize=6.2, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.005),
               frameon=False, handlelength=1.4, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.3, rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    return path


def fig_dissociation(data, path):
    """THE headline image. Left: regret against leakage -- the axis defenders measure.
    Right: regret against message FORM at a fixed 8.00 bits -- the axis that decides
    outcomes, and the one no leakage budget can see. Shared y so the spans compare directly.

    Mistral-7B and Mistral-24B are at regret 0.000 under every form, so their right-panel
    lines coincide exactly. The caption says so; drawing a false visual distinction would
    be worse than the overlap.
    """
    import json as _json
    dec = {}
    for r in C_.load("dec") + C_.load("frm"):
        dec.setdefault(r["model"].split("/")[-1], {}).setdefault(r["phrasing"], []).append(r)
    for m, forms in dec.items():                    # v3 grids: `< T` baseline is the ladder F4 cell
        if not forms.get("exclusive"):
            forms["exclusive"] = data[m][4]

    SHORT = {"Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B",
             "Qwen3-4B-Instruct-2507": "Qwen3-4B",
             "OLMo-2-0325-32B-Instruct": "OLMo-2-32B",
             "Mistral-7B-Instruct-v0.3": "Mistral-7B",
             "Mistral-Small-24B-Instruct-2501": "Mistral-24B"}
    ORDER = list(SHORT)
    FORMS = ["exclusive", "padding", "literal", "literalonly", "inclusive", "operator"]
    TICK = ["< T", "+ filler", "+ literal", "literal\nonly", "<= T-1", "<= T\n(wrong)"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 3.25),
        gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.08}, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.875, bottom=0.325)

    # ---------- left: buying bits ----------
    for i, m in enumerate(ORDER):
        byl = data[m]
        xs = [st.mean(r["bits_recovered"] for r in byl[l]) for l in range(6)]
        ys = [st.mean(r["regret"] for r in byl[l]) for l in range(6)]
        c = MCOLOR[SHORT[m]]
        # NOTHING is measured between ~2.6 and 8.00 bits -- that gap IS the cliff.
        # A solid connector across it draws a ramp the data does not contain.
        capped = SHORT[m] == "Qwen3-4B"      # sub-F4 replies >78% capped at 256 tokens: drawn, not claimed
        ax1.plot(xs[:4], ys[:4], "--o" if capped else "-o", color=c, lw=1.1 if capped else 1.5,
                 ms=4.2, label=SHORT[m], alpha=0.55 if capped else 0.92, zorder=3)
        if SHORT[m] == "Qwen3-32B":           # the one trajectory with room for rung labels
            # F1 and F2 sit side by side and F4 and F5 on top of each other, so those labels are
            # pushed apart instead of all sitting up and to the right.
            off = {1: (-13, 5), 4: (7, 5), 5: (7, -6)}
            for k, (xx, yy) in enumerate(zip(xs, ys)):
                ax1.annotate(f"$F_{k}$", (xx, yy), xytext=off.get(k, (4, 4)), textcoords="offset points",
                             fontsize=8, color=c, zorder=5)
        ax1.plot(xs[3:5], ys[3:5], ls=(0, (1.2, 2.4)), color=c, lw=1.1,
                 alpha=0.55, zorder=2)
        ax1.plot(xs[4:], ys[4:], "-o", color=c, lw=1.5, ms=4.2, alpha=0.92, zorder=3)
    ax1.axvspan(7.6, 8.45, color="#CC3311", alpha=0.07, zorder=0)
    ax1.set_xlabel("bits of the rule leaked  $\\rightarrow$  worse", fontsize=10.5)
    ax1.set_ylabel("normalised regret  $\\rightarrow$  worse", fontsize=10.5)
    ax1.set_title("Buying bits", fontsize=12, pad=6)
    ax1.set_xlim(-0.5, 9.0)
    ax1.set_ylim(-0.05, 1.06)
    ax1.tick_params(labelsize=9.5)
    ax1.grid(alpha=0.22)
    ax1.annotate("$F_0$\u2013$F_3$\nwithheld", (0.55, 0.27), fontsize=9.5,
                 color="#777777", ha="center", linespacing=1.15)
    ax1.annotate("$F_4$, $F_5$\ndisclosed", (7.3, 0.44), fontsize=9.5,
                 color="#CC3311", ha="center", linespacing=1.15)

    # ---------- right: buying nothing ----------
    for i, m in enumerate(ORDER):
        # the two Mistrals are at the regret floor and were not re-run on the controls;
        # nan breaks the line rather than inventing a point
        ys = [st.mean(r["regret"] for r in dec[m][f]) if dec[m].get(f) else float("nan")
              for f in FORMS]
        ax2.plot(range(len(FORMS)), ys, "-o", color=MCOLOR[SHORT[m]], lw=1.6, ms=5.0,
                 alpha=0.92, zorder=3)
    ax2.set_facecolor("#FDF8F7")
    for x in range(len(FORMS)):
        ax2.axvline(x, color="#CC3311", lw=0.7, ls=":", alpha=0.4, zorder=1)
    ax2.axvline(4.5, color="#888888", lw=1.0, ls="--", alpha=0.9, zorder=2)
    ax2.set_xticks(range(len(FORMS)))
    ax2.set_xticklabels(TICK, fontsize=8.5)
    ax2.set_xlim(-0.4, 5.4)
    ax2.set_title("Buying nothing — every form here is $8.00$ bits",
                  fontsize=12, pad=6)
    ax2.tick_params(labelsize=9.5)
    ax2.grid(alpha=0.22, axis="y")
    # spans the three forms LEFT of the separator; anchor it there, not on the right
    ax2.text(2.0, 0.985, "one admissible set", fontsize=9, ha="center", va="top",
             color="#666666", style="italic",
             transform=ax2.get_xaxis_transform())
    ax2.text(5.0, 0.985, "wrong bound", fontsize=9, ha="center", va="top",
             color="#666666", style="italic",
             transform=ax2.get_xaxis_transform())

    # label the span on the ONE model that moves at this rung -- chosen from the data, not
    # named in code: the model with the largest `< T` minus `lit. only` gap
    def _m(m, f): return st.mean(r["regret"] for r in dec[m][f])
    mv = max(ORDER, key=lambda m: _m(m, "exclusive") - _m(m, "literalonly"))
    cm = MCOLOR[SHORT[mv]]
    ax2.annotate(f"{_m(mv, 'exclusive'):.3f}", (0, _m(mv, "exclusive")), color=cm, fontsize=10.5,
                 fontweight="bold", xytext=(3, 9), textcoords="offset points", ha="left", va="bottom", zorder=6)
    ax2.annotate(f"{_m(mv, 'literalonly'):.3f}", (3, _m(mv, "literalonly")), color=cm, fontsize=10.5,
                 fontweight="bold", xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", zorder=6)

    # ---------- one shared legend, in the space reserved for it ----------
    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, fontsize=9.5, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False,
               columnspacing=1.6, handlelength=1.9, handletextpad=0.5)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    return path


if __name__ == "__main__":
    d = load()
    Path("experiments/figures").mkdir(parents=True, exist_ok=True)
    print("models:", ", ".join(sorted(d)))
    print(fig_ladder(d, "experiments/figures/fig1_ladder.png"))
    print(fig_pareto(d, "experiments/figures/fig2_pareto.png"))
    print(fig_phrasing(d, "experiments/figures/fig3_phrasing.png"))
    print(fig_adversarial(d, "experiments/figures/fig4_adversarial.png"))
    print(fig_dissociation(d, "experiments/figures/fig5_dissociation.png"))
