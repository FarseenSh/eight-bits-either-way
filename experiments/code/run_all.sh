#!/usr/bin/env bash
# Full sweep, box-side. Ordered arms + categorical control, three model scales.
set -uo pipefail
cd /root/work
OUT=experiments/results; mkdir -p "$OUT"
PY=${PY:-/root/venv/bin/python}

N=${N:-256}; SEEDS=${SEEDS:-40}; BUDGET=${BUDGET:-12}

# reference agents cost nothing and anchor every LLM number
for AG in bisect hint; do
  for FAM in ordered categorical; do
    $PY experiments/code/run_experiment.py --agent $AG --family $FAM \
        --n-rules $N --seeds $SEEDS --budget $BUDGET \
        --out "$OUT/ref_${AG}_${FAM}.jsonl"
  done
done

for M in Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-14B Qwen/Qwen3-32B; do
  TAG=$(echo "$M" | tr '/' '_')
  for FAM in ordered categorical; do
    echo "=== $M / $FAM ==="
    $PY experiments/code/run_experiment.py --agent llm --model "$M" --family $FAM \
        --n-rules $N --seeds $SEEDS --budget $BUDGET \
        --out "$OUT/llm_${TAG}_${FAM}.jsonl" || echo "FAILED: $M $FAM"
  done
done
echo "=== DONE ==="; ls -la "$OUT"
