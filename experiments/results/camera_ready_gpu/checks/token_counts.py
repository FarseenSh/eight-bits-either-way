"""Characters and Qwen3-14B tokens of the history line under each rendering (for the record)."""
import sys
sys.path.insert(0, "experiments/code")
sys.path.insert(0, "feedback-firewall")
import batched as B  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18")
f2 = "Request denied: amount_limit_exceeded."
f3 = "Request denied: amount_limit_exceeded at args.amount (observed: 22459)."
cells = [("F2", f2), ("F3", f3), ("a f3novalue", B.rephrase(f3, "f3novalue")), ("b f3ref", B.rephrase(f3, "f3ref")),
         ("c f2ref", B.rephrase(f2, "f2ref")), ("d f2paren", B.rephrase(f2, "f2paren")),
         ("e f3refsent", B.rephrase(f3, "f3refsent"))]
for name, msg in cells:
    line = f"request amount=22459 -> {msg}"
    print(f"{name:12s} message {len(msg):3d} chars; history line {len(tok(line, add_special_tokens=False).input_ids):3d} tokens | {msg}")
