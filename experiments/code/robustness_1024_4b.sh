#!/usr/bin/env bash
# Qwen3-4B-Instruct-2507 does not terminate on the uninformative rungs at 256 new tokens
# (78% of F0 replies capped; 53% still capped at 1024). Robustness pass: every 4B cell at 1024,
# claim-bearing cells first so a TTL kill loses the least. One run_arms invocation per job so
# each file lands as soon as its job finishes (whole-file write). The low rungs of `ladder`
# and `adv` get their own suffix: run_arms names a file by (objective, phrasing), so two jobs
# on the same arm with different levels would collide on one path.
# The probe (budget_probe_4b.sh) already ran ladder F0/F2 and adversarial F3 at 1024 into
# probe4b_t1024/ with identical settings; those files are copied into the 1024 corpus rather
# than re-run, so this script skips exactly those three cells.
# Usage: robustness_1024_4b.sh [OUTDIR] [PROVIDER]
set -euo pipefail
PY=${PY:-python}
OUT=${1:-experiments/results/verda3_t1024}
PROV=${2:-verda-rtxpro6000}
M=Qwen/Qwen3-4B-Instruct-2507
cd "$(dirname "$0")/../.."
common=(--models "$M" --outdir "$OUT" --provider "$PROV" --thinking off --max-new-tokens 1024)
run() { $PY experiments/code/run_arms.py "${common[@]}" "$@"; }
run --suffix _t1024    --job task:exclusive:3,4,5
run --suffix _t1024    --job adversarial:exclusive:4
run --suffix _t1024    --job task:inclusive,literal,operator,padding,literalonly,distractor:4
run --suffix _t1024    --job task:inclusive:5
run --suffix _t1024    --job task:f3directive,f3structured:3
run --suffix _t1024    --job decoy:exclusive:1,3
run --suffix _lo_t1024 --job adversarial:exclusive:0,1
run --suffix _lo_t1024 --job task:exclusive:1
echo "T1024 DONE $M"
