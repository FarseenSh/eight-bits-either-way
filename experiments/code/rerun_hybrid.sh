#!/usr/bin/env bash
# Tier 1: one hybrid-thinking model, every arm it appears in, thinking OFF, 96 tokens.
# One box per model. Usage:  rerun_hybrid.sh Qwen/Qwen3-14B [OUTDIR] [PROVIDER]
set -euo pipefail
M=${1:?model id}
OUT=${2:-experiments/results/verda3}
PROV=${3:-verda-rtxpro6000}
PY=${PY:-python}
cd "$(dirname "$0")/../.."
$PY experiments/code/run_arms.py --models "$M" --outdir "$OUT" --provider "$PROV" \
  --thinking off --max-new-tokens 96 \
  --job task:exclusive:0,1,2,3,4,5 \
  --job adversarial:exclusive:0,1,3,4 \
  --job decoy:exclusive:1,3 \
  --job task:inclusive,literal,operator,padding,literalonly,distractor:4 \
  --job task:inclusive:5 \
  --job task:f3directive,f3structured:3
echo "TIER1 DONE $M"
