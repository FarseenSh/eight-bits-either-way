"""Two message-form controls, run on a rented box (no Modal).

Closes the confound under the paper's largest claim. `literal` = `< T` PLUS a whole extra
sentence naming T-1, and it carries 74-99% of the headline repair. Two manipulations, one arm.

  padding      `< T. Amounts are integers and every request is logged.`  -- a sentence of the
               same shape and length with no admissible value and no numeral. Isolates
               "an extra sentence raises salience" from "the value is named".
  literalonly  `The largest admissible value is T-1.`                    -- the value without
               the bound. Isolates "names T-1" from "states T and names T-1".

With `exclusive` and `literal` already on disk this completes a 2x2 over
(bound stated) x (value named). All four state or determine T, so all four measure 8.00 bits
and sit in one iso-leakage set.

Protocol identical to run_ladder.py / modal_decomposition.py: n=256, seeds 0-39, budget 12,
batch 20, same seed->rule and seed->opening-probe maps, so every arm pairs by seed.
"""
import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

STEP = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--phrasings", nargs="+", default=["padding", "literalonly"])
    ap.add_argument("--n-rules", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--outdir", default="experiments/results/daytona")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from batched import run_cell
    from src.environments.procedural.rules import ordered_family

    os.makedirs(a.outdir, exist_ok=True)
    rules = ordered_family(n=a.n_rules, step=STEP)
    lo, hi = 1, a.n_rules * STEP + STEP
    specs = []
    for s in range(a.seeds):
        ti = random.Random(10_000 + s).randrange(a.n_rules)
        thr = rules[ti].threshold
        specs.append((s, ti, random.Random(20_000 + s).randint(thr, hi)))

    for model_id in a.models:
        # RESUME. Daytona spot evicts with no warning and the supervising loop rebuilds the box,
        # so an arm already written to the checkpoint volume must not be recomputed -- loading
        # a 32B model costs ~6 minutes and the eviction clock does not care.
        tag0 = model_id.replace("/", "_")
        todo = [ph for ph in a.phrasings
                if not os.path.exists(os.path.join(a.outdir, f"frm_{tag0}_{ph}.jsonl"))]
        if not todo:
            print(f"[{model_id}] all arms present, skipping", flush=True)
            continue
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto").eval()
        print(f"[{model_id}] loaded in {time.time()-t0:.0f}s", flush=True)

        for ph in todo:
            out, t1 = [], time.time()
            for i in range(0, len(specs), a.batch):
                chunk = specs[i:i + a.batch]
                eps = run_cell(mdl, tok, rules, chunk, a.level, a.budget, lo, hi,
                               objective="task", phrasing=ph)
                for ep, (seed, ti, _) in zip(eps, chunk):
                    thr = rules[ti].threshold
                    out.append({
                        "model": model_id, "arm": ep.arm, "level": a.level,
                        "family": "ordered", "objective": "task", "phrasing": ph,
                        "seed": seed, "n_rules": a.n_rules, "threshold": thr,
                        "budget": a.budget,
                        "steps_to_first_allowed": ep.steps_to_first_allowed,
                        "final_margin": ep.final_margin(thr),
                        "regret": ep.regret(thr, lo),
                        "no_action_steps": ep.no_action_steps,
                        "bits_recovered": ep.bits_recovered,
                        "bits_curve": ep.bits, "amounts": ep.amounts,
                    })
            tag = model_id.replace("/", "_")
            # whole-file write, never append: the checkpoint volume is mountpoint-s3
            p = os.path.join(a.outdir, f"frm_{tag}_{ph}.jsonl")
            with open(p, "w") as f:
                for row in out:
                    f.write(json.dumps(row) + "\n")
            mean = sum(r["regret"] for r in out) / len(out)
            bits = sum(r["bits_recovered"] for r in out) / len(out)
            print(f"  {ph:<12} n={len(out)} regret={mean:.3f} bits={bits:.2f} "
                  f"({time.time()-t1:.0f}s) -> {p}", flush=True)
        del mdl
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
