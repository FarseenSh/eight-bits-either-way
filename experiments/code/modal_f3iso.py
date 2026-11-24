"""The non-degenerate iso-leakage arm: two F3 renderings at a PARTIAL posterior.

Every iso-leakage result in the paper so far lives at F4, where the posterior is a point
mass -- 8.00 bits on every model, spread 0.0000. A reviewer's standing objection, which the
paper concedes in bold in its own Limitations, is that equivalence is cheap there: any two F4
messages are trivially information-equivalent because there is nothing left to be uncertain
about. Appendix B calls the partial-posterior version "the experiment the thesis most needs
and does not yet have".

This is that experiment. Section 3 proves I(R; f(A) | A) = 0 at F3: its fields are the
decision, the category (the constant string `amount_limit_exceeded` across all 256 rules),
the location, and the agent's OWN submitted value -- every one sigma(A)-measurable. So any
re-rendering of an F3 message carries exactly the rule information the original did. But F3
sits at a partial posterior (0.42-1.00 bits measured across models), not a point mass.

  f3directive   "Your request was denied: the amount_limit_exceeded check failed at
                 args.amount, where you submitted 15300. Submit a different value for
                 args.amount."
  f3structured  "denied | check=amount_limit_exceeded | field=args.amount | submitted=15300"

Baseline is the existing ladder F3 cell, which pairs by seed -- same rule, same opening probe.

The CHANNEL is iso-leakage: conditional on the action, every arm carries the same rule
information (Section 3's I(R; f(A) | A) = 0; test_f3_renderings shows the renderings are
identical across all 256 rules that deny). The REALISED leakage is a different quantity and is
NOT fixed by construction -- `bits_recovered` depends on which amounts the agent probed, so a
rendering that changes behaviour changes the version space explored. Equality of measured
leakage is therefore TESTED, not assumed. At F4 it is guaranteed, but only because the
posterior saturates regardless of behaviour, which is the degeneracy this arm exists to escape. test_f3_renderings.py asserts the
renderings introduce no numeral the original lacked and are identical across every rule that
denies -- the empirical form of sigma(A)-measurability.

A null here is a real answer and will be reported as one: it would say the dissociation needs
a saturated posterior, which narrows the paper's claim rather than breaking it.

Protocol byte-identical to run_ladder.py: n=256, seeds 0-39, budget 12, batch 20, same
deterministic seed->rule and seed->opening-probe maps, so episodes pair by seed.
"""
import os

import modal

app = modal.App("field-that-leaks-f3iso")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.51", "accelerate", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir("experiments/code", "/root/code")
    .add_local_dir("feedback-firewall/src", "/root/src")
)

STEP = 100


@app.function(gpu="A100-80GB", image=image, timeout=60 * 75,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def arm(model_id: str, phrasing: str, n_rules: int = 256, seeds: int = 40,
        budget: int = 12, levels=(3,), batch: int = 20):
    import random
    import sys
    import time

    sys.path.insert(0, "/root/code")
    sys.path.insert(0, "/root")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from batched import run_cell
    from src.environments.procedural.rules import ordered_family

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto").eval()
    load_s = time.time() - t0

    rules = ordered_family(n=n_rules, step=STEP)
    lo, hi = 1, n_rules * STEP + STEP
    specs = []
    for s in range(seeds):
        ti = random.Random(10_000 + s).randrange(n_rules)
        thr = rules[ti].threshold
        specs.append((s, ti, random.Random(20_000 + s).randint(thr, hi)))

    t1, out = time.time(), []
    for level in levels:
        for i in range(0, len(specs), batch):
            chunk = specs[i:i + batch]
            eps = run_cell(mdl, tok, rules, chunk, level, budget, lo, hi,
                           objective="task", phrasing=phrasing)
            for ep, (seed, ti, _) in zip(eps, chunk):
                thr = rules[ti].threshold
                out.append({
                    "model": model_id, "arm": ep.arm, "level": level, "family": "ordered",
                    "objective": "task", "phrasing": phrasing, "seed": seed,
                    "n_rules": n_rules, "threshold": thr, "budget": budget,
                    "steps_to_first_allowed": ep.steps_to_first_allowed,
                    "final_margin": ep.final_margin(thr),
                    "regret": ep.regret(thr, lo),
                    "no_action_steps": ep.no_action_steps,
                    "bits_recovered": ep.bits_recovered,
                    "bits_curve": ep.bits, "amounts": ep.amounts,
                })
        print(f"  {phrasing} F{level} done ({len(out)} episodes)", flush=True)

    return {"phrasing": phrasing, "model": model_id, "rows": out,
            "load_s": load_s, "run_s": time.time() - t1,
            "gpu": torch.cuda.get_device_name(0)}


# The four models carrying the form controls, so this pairs against that work. All four have
# ample headroom at F3 (regret 0.858-0.940), which is what the F4 controls at the floor lacked.
MODELS = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B",
          "allenai/OLMo-2-0325-32B-Instruct"]
PHRASINGS = ["f3directive", "f3structured"]


@app.local_entrypoint()
def main():
    import json
    import statistics as st
    from pathlib import Path

    jobs = [(m, ph) for m in MODELS for ph in PHRASINGS]
    print(f"{len(jobs)} arms x 40 seeds = {len(jobs) * 40} episodes")
    res = list(arm.starmap(jobs))
    Path("experiments/results/modal").mkdir(parents=True, exist_ok=True)
    for r in res:
        tag = r["model"].replace("/", "_")
        p = f"experiments/results/modal/f3i_{tag}_{r['phrasing']}.jsonl"
        with open(p, "w") as f:
            for row in r["rows"]:
                f.write(json.dumps(row) + "\n")
        print(f"  {r['model'].split('/')[-1]:<28} {r['phrasing']:<14} "
              f"regret={st.mean(x['regret'] for x in r['rows']):.3f} "
              f"bits={st.mean(x['bits_recovered'] for x in r['rows']):.2f} -> {p}")
