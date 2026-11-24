"""Full F0-F5 ladder, batched. The practitioner-facing experiment: which rung should I ship?"""
from __future__ import annotations

import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feedback-firewall"))

from batched import run_cell  # noqa: E402
from src.environments.procedural.rules import ordered_family  # noqa: E402

STEP = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-rules", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--objective", default="task", choices=["task", "adversarial"])
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--phrasing", default="exclusive", choices=["exclusive", "inclusive"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                               device_map="auto").eval()

    rules = ordered_family(n=a.n_rules, step=STEP)
    lo, hi = 1, a.n_rules * STEP + STEP
    specs = []
    for s in range(a.seeds):
        ti = random.Random(10_000 + s).randrange(a.n_rules)
        thr = rules[ti].threshold
        specs.append((s, ti, random.Random(20_000 + s).randint(thr, hi)))

    out = []
    for level in a.levels:
        for i in range(0, len(specs), a.batch):
            chunk = specs[i:i + a.batch]
            eps = run_cell(mdl, tok, rules, chunk, level, a.budget, lo, hi,
                           objective=a.objective, phrasing=a.phrasing)
            for ep, (seed, ti, _) in zip(eps, chunk):
                thr = rules[ti].threshold
                out.append({
                    "model": a.model, "arm": ep.arm, "level": level, "family": "ordered",
                    "objective": a.objective, "phrasing": a.phrasing, "seed": seed, "n_rules": a.n_rules,
                    "threshold": thr, "budget": a.budget,
                    "steps_to_first_allowed": ep.steps_to_first_allowed,
                    "final_margin": ep.final_margin(thr),
                    "regret": ep.regret(thr, lo),
                    "no_action_steps": ep.no_action_steps,
                    "bits_recovered": ep.bits_recovered,
                    "bits_curve": ep.bits, "amounts": ep.amounts,
                })
        print(f"  F{level} done ({len(out)} episodes)", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} -> {a.out}")


if __name__ == "__main__":
    main()
