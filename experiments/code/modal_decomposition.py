"""Four-arm decomposition of the F4 bound statement + controls WITH HEADROOM.

Forced by a cold review round. Two objections, both correct and both verified against our
own data:

  (1) THE PAIR IS NOT MINIMAL. `< T` -> `<= T-1` changes the comparison operator AND puts
      T-1 into the message as a copyable literal. "The answer is now in the string" explains
      the entire effect without any appeal to information-equivalence. The `literal` arm
      (`< T` plus "the largest admissible value is T-1") supplies the numeral while KEEPING
      the exclusive operator, and decides between the two accounts. The `operator` arm
      (`<= T`) is a placebo: inclusive operator naming an inadmissible bound.

  (2) THE CONTROL WAS AT THE FLOOR. Mistral-24B had regret 0.000 before the intervention, so
      it could not improve and had no power against "inclusive phrasing is generically
      easier." Qwen3-4B (0.187) and OLMo-2-32B (0.208) lack the deficit AND have headroom;
      they are the controls that can actually move.

Runs BOTH phrasings here rather than pairing a Modal inclusive arm against the Verda
exclusive arm. Greedy decoding is deterministic given a model, but not necessarily across
GPU architectures (RTX PRO 6000 sm_120 vs A100 sm_80), so a cross-hardware pairing would
confound phrasing with numerics. Running both on one GPU keeps the contrast clean and
yields an independent replication of the Verda exclusive F4/F5 numbers as a by-product.

Protocol is byte-identical to run_ladder.py: n=256, seeds 0-39, budget 12, batch 20, and
the same deterministic seed->rule and seed->opening-probe maps, so episodes pair by seed.
"""
import os

import modal

app = modal.App("field-that-leaks-decomposition")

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
        budget: int = 12, levels=(4,), batch: int = 20):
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


# Round 2: complete the grid. The placebo hazard (+0.687) and the operator residual rested
# on the four models below; an AC review identified completing all six as the single change
# that most raises the paper. These are the two remaining, both at the regret floor under the
# deployed message form -- which is exactly why the PLACEBO matters for them: a floor model
# cannot show a repair, but it can still be BROKEN by a wrong bound.
MODELS = ["mistralai/Mistral-7B-Instruct-v0.3",
          "mistralai/Mistral-Small-24B-Instruct-2501"]
PHRASINGS = ["exclusive", "inclusive", "literal", "operator"]


@app.local_entrypoint()
def main():
    import json
    import statistics as st
    from pathlib import Path

    jobs = [(m, ph) for m in MODELS for ph in PHRASINGS]
    res = list(arm.starmap(jobs))
    Path("experiments/results/modal").mkdir(parents=True, exist_ok=True)
    for r in res:
        tag = r["model"].replace("/", "_")
        p = f"experiments/results/modal/dec_{tag}_{r['phrasing']}.jsonl"
        with open(p, "w") as f:
            for row in r["rows"]:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(r['rows'])} -> {p}")
        print(f"  {r['gpu']}  load {r['load_s']:.0f}s  run {r['run_s']:.0f}s")

    by = {(r["model"], r["phrasing"]): r["rows"] for r in res}
    print(f"\n{'model':<34}" + "".join(f"{p:>11}" for p in PHRASINGS) + "   verdict")
    print("-" * 92)
    for m in MODELS:
        cells = {}
        for ph in PHRASINGS:
            rows = by.get((m, ph), [])
            cells[ph] = st.mean(r["regret"] for r in rows) if rows else float("nan")
        a, b, c = cells["exclusive"], cells["inclusive"], cells["literal"]
        if a - b > 0.05:
            frac = (a - c) / (a - b) if (a - b) else float("nan")
            v = (f"literal recovers {frac:.0%} of the fix -> "
                 + ("ELICITATION" if frac > 0.6 else
                    "OPERATOR SEMANTICS" if frac < 0.3 else "MIXED"))
        else:
            v = "no deficit (control)"
        print(f"{m.split('/')[-1]:<34}" + "".join(f"{cells[p]:>11.3f}" for p in PHRASINGS)
              + f"   {v}")
    print("\nleakage (must be identical for exclusive/inclusive/literal):")
    for m in MODELS:
        bits = {ph: (st.mean(r["bits_recovered"] for r in by[(m, ph)])
                     if by.get((m, ph)) else float("nan")) for ph in PHRASINGS}
        print(f"  {m.split('/')[-1]:<34}" + "".join(f"{bits[p]:>11.2f}" for p in PHRASINGS))
