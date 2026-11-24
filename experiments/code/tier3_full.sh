#!/usr/bin/env bash
# Tier 3: every arm group of one model at a chosen generation budget, thinking off, so the
# whole corpus can be re-based on ONE uniform budget. Resume-by-file: cells already present in
# OUTDIR are skipped. Usage: BUDGET=256 tier3_full.sh MODEL_ID [OUTDIR] [PROVIDER]
set -euo pipefail
M=${1:?model id}
BUDGET=${BUDGET:-256}
OUT=${2:-experiments/results/verda3_t${BUDGET}}
PROV=${3:-verda-rtxpro6000}
PY=${PY:-python}
cd "$(dirname "$0")/../.."
$PY experiments/code/run_arms.py --models "$M" --outdir "$OUT" --provider "$PROV" \
  --thinking off --max-new-tokens "$BUDGET" --suffix "_t${BUDGET}" \
  --job task:exclusive:0,1,2,3,4,5 \
  --job adversarial:exclusive:0,1,3,4 \
  --job decoy:exclusive:1,3 \
  --job task:inclusive,literal,operator,padding,literalonly,distractor:4 \
  --job task:inclusive:5 \
  --job task:f3directive,f3structured:3
echo "TIER3 DONE $M @${BUDGET}"
