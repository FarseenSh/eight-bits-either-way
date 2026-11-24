"""Qwen3-14B phrasing arm on Modal — the second treatment model.

Qwen3-14B shows a signature identical to Qwen3-32B's (1/40 optimal requests at F4), so the
inclusive rewrite is EXPECTED to rescue it. Expected is not measured; this measures it.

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

app = modal.App("field-that-leaks-14b-phrasing")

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
        budget: int = 12, levels=(4, 5), batch: int = 20):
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


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-14B"):
    import json
    import statistics as st
    from pathlib import Path

    res = list(arm.starmap([(model, "exclusive"), (model, "inclusive")]))
    Path("experiments/results/modal").mkdir(parents=True, exist_ok=True)
    tag = model.replace("/", "_")
    for r in res:
        p = f"experiments/results/modal/phr_{tag}_{r['phrasing']}.jsonl"
        with open(p, "w") as f:
            for row in r["rows"]:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(r['rows'])} -> {p}")
        print(f"  {r['gpu']}  load {r['load_s']:.0f}s  run {r['run_s']:.0f}s")

    by = {r["phrasing"]: r["rows"] for r in res}
    print(f"\n{'arm':<6}{'exclusive':>12}{'inclusive':>12}{'Δ regret':>11}{'bits e/i':>14}")
    for a in ("F4", "F5"):
        e = [r for r in by["exclusive"] if r["arm"] == a]
        i = [r for r in by["inclusive"] if r["arm"] == a]
        me, mi = st.mean(r["regret"] for r in e), st.mean(r["regret"] for r in i)
        be = st.mean(r["bits_recovered"] for r in e)
        bi = st.mean(r["bits_recovered"] for r in i)
        print(f"{a:<6}{me:>12.3f}{mi:>12.3f}{mi - me:>+11.3f}{f'{be:.2f}/{bi:.2f}':>14}")
