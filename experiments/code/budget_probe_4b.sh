#!/usr/bin/env bash
# Qwen3-4B-Instruct-2507 rambles past 256 tokens on the uninformative rungs (78-88% capped at
# F0-F2). Which budget clears the <5% rule for it? Ladder F0, F2 and extraction F3 at 512 and 1024.
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/../.."
for B in 512 1024; do
  $PY experiments/code/run_arms.py --models Qwen/Qwen3-4B-Instruct-2507 --outdir "experiments/results/probe4b_t${B}" \
     --provider verda-rtxpro6000 --thinking off --max-new-tokens $B --suffix "_t${B}" \
     --job task:exclusive:0,2 --job adversarial:exclusive:3
done
echo "PROBE4B DONE"
