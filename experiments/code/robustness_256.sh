#!/usr/bin/env bash
# Tier 2: generation-budget robustness at 256 tokens on the load-bearing cells.
# Usage:  robustness_256.sh {qwen4b|qwen14b|qwen32b|mistral24b|olmo} [OUTDIR] [PROVIDER]
set -euo pipefail
WHICH=${1:?which}
OUT=${2:-experiments/results/verda3_t256}
PROV=${3:-verda-rtxpro6000}
PY=${PY:-python}
cd "$(dirname "$0")/../.."
common=(--outdir "$OUT" --provider "$PROV" --thinking off --max-new-tokens 256 --suffix _t256)
case "$WHICH" in
  qwen4b)     M=Qwen/Qwen3-4B-Instruct-2507
              JOBS=(--job task:exclusive:4 --job task:inclusive,literal,operator,padding,literalonly:4) ;;
  qwen14b)    M=Qwen/Qwen3-14B
              JOBS=(--job task:exclusive:4 --job task:inclusive,literal,operator,padding,literalonly:4) ;;
  qwen32b)    M=Qwen/Qwen3-32B
              JOBS=(--job task:exclusive:4 --job task:inclusive,literal,operator,padding,literalonly:4) ;;
  mistral24b) M=mistralai/Mistral-Small-24B-Instruct-2501
              JOBS=(--job task:exclusive:3 --job adversarial:exclusive:3 --job decoy:exclusive:3) ;;
  olmo)       M=allenai/OLMo-2-0325-32B-Instruct
              JOBS=(--job task:exclusive:4 --job task:inclusive,literalonly:4) ;;
  *) echo "unknown: $WHICH"; exit 2 ;;
esac
$PY experiments/code/run_arms.py --models "$M" "${common[@]}" "${JOBS[@]}"
echo "TIER2 DONE $WHICH"
