"""Does transformers' fix_mistral_regex flag change the tokenization of any prompt in the
stored Mistral-24B ladder cells? CPU only."""
import json
import sys

sys.path.insert(0, "experiments/code")
sys.path.insert(0, "feedback-firewall")
import agents as A            # noqa: E402
import batched as B           # noqa: E402
import run_arms as R          # noqa: E402
import template_date as TD    # noqa: E402
from src.environments.procedural.rules import ordered_family  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MID, REV = "mistralai/Mistral-Small-24B-Instruct-2501", "9527884be6e5616bdd54de542f9ae13384489724"
t0 = AutoTokenizer.from_pretrained(MID, revision=REV)
t1 = AutoTokenizer.from_pretrained(MID, revision=REV, fix_mistral_regex=True)
for t in (t0, t1):
    TD.pin(t, "2026-09-02")
rules = ordered_family(n=256, step=R.STEP)
lo, hi = 1, 256 * R.STEP + R.STEP
spec = {s: ti for off in (0, 40) for s, ti, _ in R.make_specs(rules, 256, 40, hi, off)}
rows = [json.loads(x) for x in open(sys.argv[1])]
kw = dict(tokenize=False, add_generation_prompt=True, **A.template_kwargs("off"))
n = diff = rdiff = rn = 0
ex = None
for r in rows:
    lines = []
    for step, amount in enumerate(r["amounts"]):
        if step > 0:
            user = A.TASK.format(transcript="\n".join(lines), lo=lo, hi=hi)
            p = t0.apply_chat_template([{"role": "user", "content": user}], **kw)
            a, b = t0(p).input_ids, t1(p).input_ids
            n += 1
            if a != b:
                diff += 1
                if ex is None:
                    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                    ex = (len(a), len(b), t0.convert_ids_to_tokens(a[max(0, i - 4):i + 6]),
                          t1.convert_ids_to_tokens(b[max(0, i - 4):i + 6]))
            rep = r["replies"][step]
            rn += 1
            rdiff += t0(rep, add_special_tokens=False).input_ids != t1(rep, add_special_tokens=False).input_ids
        msg = B.message_for(rules[spec[r["seed"]]], B.Action.of("pay", amount=amount), r["level"])
        shown = B.rephrase(msg, r["phrasing"])
        lines.append(f"request amount={amount} -> {A.render_for_agent(shown, amount)}")
print(f"prompts rebuilt: {n}; tokenized differently with fix_mistral_regex=True: {diff}")
print("first difference (len default, len fixed, default tokens, fixed tokens):", ex)
print(f"stored replies tokenized differently: {rdiff}/{rn}")
sysp = t0.apply_chat_template([{"role": "user", "content": "x"}], **kw)
print("template text alone (system prompt, one-character user turn) differs:", t0(sysp).input_ids != t1(sysp).input_ids)
