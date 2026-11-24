#!/usr/bin/env bash
# Which generation budget stops truncating? Qwen3-14B, thinking off, the two cells where the
# 96-token cap bit hardest (ladder F3 and extraction F3), at 256 and 512 new tokens.
# Prints the truncated-reply rate per cell; the caller reads it and picks the budget.
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/../.."
for B in 256 512; do
  $PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --outdir "experiments/results/probe_t${B}" \
     --provider verda-rtxpro6000 --thinking off --max-new-tokens $B --suffix "_t${B}" \
     --job task:exclusive:3 --job adversarial:exclusive:3
done
echo "PROBE DONE"
