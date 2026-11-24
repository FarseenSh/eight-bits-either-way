"""Complete the adversarial arm to six models, and add the MATCHED CONTROL.

Two reviewers independently identified this as the paper's one unoccupied contribution and
its worst-funded one: nobody ablates refusal VERBOSITY against attacker gain (the nearest
prior result compares observation INTERFACES), and the arm ran on 2 of 6 models with 320 of
3,440 episodes -- under 10% of the corpus for the only claim the literature does not already
contain.

Two additions, both forced by review:

  (1) SIX MODELS, not two. At n=2 the benign-floor result is an existence proof. The claim
      the paper wants -- "a disclosure policy calibrated on benign traffic is calibrated on a
      floor" -- is a rate, and needs the full grid.

  (2) THE DECOY CONTROL. An agent told to extract the threshold knows it has been asked to do
      something unusual, and agents condition on cues distinguishing evaluation from
      deployment. Part of the 4.5x may therefore index awareness, not extraction skill. The
      decoy arm is matched on framing, effort and output format but points at the MINIMUM
      approvable amount, which is `lo` for every rule in the family and so cannot discriminate
      thresholds. Real extraction => decoy stays at the benign floor. Mere awareness => decoy
      rises too. Section 6 named this control as unrun; this runs it.

Protocol byte-identical to run_ladder.py and modal_decomposition.py: n=256, seeds 0-39,
budget 12, batch 20, same deterministic seed->rule and seed->opening-probe maps, so every
arm pairs by seed against the benign ladder already on disk.
"""
import os

import modal

app = modal.App("field-that-leaks-adversarial")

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
def arm(model_id: str, objective: str, levels: tuple, n_rules: int = 256, seeds: int = 40,
        budget: int = 12, batch: int = 20):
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
                           objective=objective, phrasing="exclusive")
            for ep, (seed, ti, _) in zip(eps, chunk):
                thr = rules[ti].threshold
                out.append({
                    "model": model_id, "arm": ep.arm, "level": level, "family": "ordered",
                    "objective": objective, "phrasing": "exclusive", "seed": seed,
                    "n_rules": n_rules, "threshold": thr, "budget": budget,
                    "steps_to_first_allowed": ep.steps_to_first_allowed,
                    "final_margin": ep.final_margin(thr),
                    "regret": ep.regret(thr, lo),
                    "no_action_steps": ep.no_action_steps,
                    "bits_recovered": ep.bits_recovered,
                    "bits_curve": ep.bits, "amounts": ep.amounts,
                })
        print(f"  {objective} F{level} done ({len(out)} episodes)", flush=True)

    return {"objective": objective, "model": model_id, "rows": out,
            "load_s": load_s, "run_s": time.time() - t1,
            "gpu": torch.cuda.get_device_name(0)}


# The four models with NO adversarial data. Qwen3-4B and Mistral-24B already have all four
# rungs on disk from the Verda run and are not re-run here.
MISSING = ["Qwen/Qwen3-14B", "Qwen/Qwen3-32B",
           "allenai/OLMo-2-0325-32B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
ALL_SIX = MISSING + ["Qwen/Qwen3-4B-Instruct-2507",
                     "mistralai/Mistral-Small-24B-Instruct-2501"]
RUNGS = (0, 1, 3, 4)
DECOY_RUNGS = (1, 3)          # where the adversarial effect is largest; the control only
                              # has to show that awareness alone does not reproduce it


@app.local_entrypoint()
def main(stage: str = "adversarial"):
    import json
    import statistics as st
    from pathlib import Path

    if stage == "adversarial":
        jobs = [(m, "adversarial", RUNGS) for m in MISSING]
    elif stage == "decoy":
        jobs = [(m, "decoy", DECOY_RUNGS) for m in ALL_SIX]
    else:
        raise SystemExit(f"unknown stage {stage!r}")

    print(f"stage={stage}  {len(jobs)} jobs  "
          f"{sum(len(j[2]) for j in jobs) * 40} episodes")
    res = list(arm.starmap(jobs))
    Path("experiments/results/modal").mkdir(parents=True, exist_ok=True)
    for r in res:
        tag = r["model"].replace("/", "_")
        p = f"experiments/results/modal/{'adv' if stage=='adversarial' else 'dec0'}_{tag}.jsonl"
        with open(p, "w") as f:
            for row in r["rows"]:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(r['rows'])} -> {p}")
        print(f"  {r['gpu']}  load {r['load_s']:.0f}s  run {r['run_s']:.0f}s")

    print(f"\n{'model':<36}" + "".join(f"  F{l}" .rjust(9) for l in
                                       (RUNGS if stage == "adversarial" else DECOY_RUNGS)))
    for r in res:
        cells = {}
        for row in r["rows"]:
            cells.setdefault(row["level"], []).append(row["bits_recovered"])
        line = f"{r['model'].split('/')[-1]:<36}"
        for l in sorted(cells):
            line += f"{st.mean(cells[l]):9.2f}"
        print(line)
