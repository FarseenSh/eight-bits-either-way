"""Modal pilot — does the LLM path work end-to-end, and how long does an episode take?

Pilot only. The real run is on Verda (Rule 5: one funded account per provider for pipeline
compute; Modal here is a smoke test, not a split of the experiment).

Also measures `replicate_noise` per design Step 5c: TWO byte-identical re-runs whose gap is
the run-to-run noise floor. That is the project_physics GATE -- if effect/replicate_noise < 3,
fix the endpoint rather than buying seeds.
"""
import os

import modal

app = modal.App("field-that-leaks-pilot")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.51", "accelerate")
    .add_local_dir("experiments/code", "/root/code")
    .add_local_dir("feedback-firewall/src", "/root/src")
)


@app.function(gpu="A10G", image=image, timeout=60 * 60,
               secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def pilot(model_id: str, n_rules: int, seeds: int, budget: int, replicate: int,
          family: str = "ordered"):
    import json
    import sys
    import time

    sys.path.insert(0, "/root/code")
    sys.path.insert(0, "/root")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from run_experiment import sweep

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    load_s = time.time() - t0

    t1 = time.time()
    rows = sweep(
        n_rules=n_rules, seeds=list(range(seeds)), budget=budget,
        levels=[3, 4], agent_name="llm", model=mdl, tokenizer=tok, family=family,
    )
    run_s = time.time() - t1
    n_eps = len(rows)
    return {
        "replicate": replicate, "model": model_id, "load_s": load_s, "run_s": run_s,
        "episodes": n_eps, "sec_per_episode": run_s / max(n_eps, 1),
        "gpu": torch.cuda.get_device_name(0), "rows": rows,
    }


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3-1.7B,Qwen/Qwen3-4B-Instruct-2507",
         n_rules: int = 64, seeds: int = 6, budget: int = 10):
    import json
    from pathlib import Path

    # two IDENTICAL calls per model -> replicate_noise (design Step 5c gate)
    ms = [m.strip() for m in models.split(",") if m.strip()]
    reps = (1,) if len(ms) > 2 else (1, 2)
    out = list(pilot.starmap([(m, n_rules, seeds, budget, r) for m in ms for r in reps]))
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    with open(os.environ.get("OUTJSON","experiments/results/modal_pilot.json"), "w") as f:
        json.dump(out, f, indent=2)
    for o in out:
        print(f"{o['model']} rep{o['replicate']}: {o['episodes']} eps, "
              f"{o['sec_per_episode']:.2f}s/ep on {o['gpu']} (load {o['load_s']:.0f}s)")
