#!/usr/bin/env bash
# Step 0 on a freshly rented box, BEFORE any Tier-1 job: prove the v3 harness does what the
# unit tests say on real generations. Qwen3-0.6B shares the hybrid chat template, so:
#   thinking=default @96 tok  -> replies are cut-off <think> blocks, truncated flags set
#   thinking=off     @96 tok  -> replies are "ANSWER: n", zero truncated flags
# Exits non-zero if either expectation fails. ~1-2 min on any GPU.
set -euo pipefail
PY=${PY:-python}
OUT=${1:-/tmp/smoke_v3}
cd "$(dirname "$0")/../.."
rm -rf "$OUT"
for mode in default off; do
  $PY experiments/code/run_arms.py --models Qwen/Qwen3-0.6B --outdir "$OUT/$mode" --provider smoke \
     --thinking $mode --max-new-tokens 96 --seeds 4 --budget 4 --batch 4 \
     --job task:exclusive:4 --job task:inclusive:4
done
$PY - "$OUT" <<'EOF'
import glob, json, sys
out = sys.argv[1]
def steps(mode):
    rs = [json.loads(l) for f in glob.glob(f"{out}/{mode}/*.jsonl") for l in open(f) if l.strip()]
    assert rs, f"no records for {mode}"
    for r in rs:
        for k in ("replies", "truncated", "truncated_steps", "thinking", "harness"):
            assert k in r, f"missing {k}"
        assert r["thinking"] == mode and r["harness"] == "v3"
    n = sum(len(r["amounts"]) - 1 for r in rs)
    trunc = sum(r["truncated_steps"] for r in rs)
    think = sum(1 for r in rs for rep in r["replies"][1:] if "<think>" in rep)
    tagged = sum(1 for r in rs for rep in r["replies"][1:] if "ANSWER" in rep.upper())
    return n, trunc, think, tagged
n_d, t_d, th_d, a_d = steps("default")
n_o, t_o, th_o, a_o = steps("off")
print(f"default: {n_d} steps, truncated {t_d}, <think> in reply {th_d}, ANSWER tag {a_d}")
print(f"off    : {n_o} steps, truncated {t_o}, <think> in reply {th_o}, ANSWER tag {a_o}")
assert t_d > 0 and th_d > 0, "default mode did not show truncated <think> replies -- harness not reproducing the v2 defect"
assert t_o == 0 and th_o == 0 and a_o == n_o, "thinking=off did not yield untruncated tagged answers -- fix is not working"
print("SMOKE OK: v3 harness reproduces the defect under default and removes it under off")
EOF
