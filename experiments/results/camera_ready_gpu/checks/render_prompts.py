"""Record what each model's chat template renders for the harness's single user turn.
Usage: python render_prompts.py OUTDIR      (tokenizers only; no GPU)"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments", "code"))
import agents as A          # noqa: E402
import template_date as TD  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MODELS = {
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "mistralai/Mistral-Small-24B-Instruct-2501": "9527884be6e5616bdd54de542f9ae13384489724",
    "allenai/OLMo-2-0325-32B-Instruct": "b96024342a77a69aa0dda815c3454a671f477463",
    "Qwen/Qwen3-32B": None,
    "Qwen/Qwen3-4B-Instruct-2507": None,
    "mistralai/Mistral-7B-Instruct-v0.3": None,
}
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rows = []
for mid, rev in MODELS.items():
    rec = {"model": mid, "requested_revision": rev}
    try:
        tok = AutoTokenizer.from_pretrained(mid, **({"revision": rev} if rev else {}))
        try:
            from huggingface_hub import HfApi
            rec["main_commit_today"] = HfApi().model_info(mid).sha
        except Exception as e:  # noqa: BLE001
            rec["main_commit_today"] = f"lookup failed: {type(e).__name__}"
        tpl = tok.chat_template
        rec["template_reads_clock"] = TD.reads_clock(tok)
        rec["template_chars"] = len(tpl) if isinstance(tpl, str) else None
        rec["rendered"] = tok.apply_chat_template(
            [{"role": "user", "content": "<<USER TURN>>"}], tokenize=False,
            add_generation_prompt=True, **A.template_kwargs("off"))
        rec["rendered_without_template"] = False
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    rows.append(rec)
    print(f"== {mid}  clock={rec.get('template_reads_clock')}  {rec.get('error', '')}")
    print(rec.get("rendered", ""))
with open(os.path.join(out, "rendered_prompts.json"), "w") as f:
    json.dump(rows, f, indent=1)
