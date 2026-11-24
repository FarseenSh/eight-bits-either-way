#!/usr/bin/env bash
# Reviewer-panel follow-up runs (2026-09-02), thinking off, 256 tokens unless stated:
#  1. held-out replication: seeds 40-79 (fresh rules + probes) on the cells carrying the two
#     behavioural findings -- Qwen3-14B and Qwen3-32B ladder F2/F3; OLMo F4 under `< T`,
#     `<= T-1`, lit. only            -> experiments/results/verda3_t256_rep/
#  2. one thinking-ON example at 96 tokens (2 seeds, Qwen3-14B F4) with replies stored, for the
#     harness appendix figure        -> experiments/results/probe_thinking_example/
#  3. Qwen3-14B and Qwen3-32B extraction (F0,F1,F3,F4) and decoy (F1,F3) at 1,024 tokens
#                                    -> experiments/results/verda3_t1024/
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/../.."
C=(--provider verda-rtxpro6000 --thinking off)
$PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --outdir experiments/results/verda3_t256_rep "${C[@]}" \
   --max-new-tokens 256 --seed-offset 40 --suffix _rep --job task:exclusive:2,3
$PY experiments/code/run_arms.py --models allenai/OLMo-2-0325-32B-Instruct --outdir experiments/results/verda3_t256_rep "${C[@]}" \
   --max-new-tokens 256 --seed-offset 40 --suffix _rep --job task:exclusive:4 --job task:inclusive,literalonly:4
$PY experiments/code/run_arms.py --models Qwen/Qwen3-32B --outdir experiments/results/verda3_t256_rep "${C[@]}" \
   --max-new-tokens 256 --seed-offset 40 --suffix _rep --job task:exclusive:2,3
echo "REPLICATION DONE"
$PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --outdir experiments/results/probe_thinking_example \
   --provider verda-rtxpro6000 --thinking default --max-new-tokens 96 --seeds 2 --suffix _think96 --job task:exclusive:4
echo "THINK EXAMPLE DONE"
for M in Qwen/Qwen3-14B Qwen/Qwen3-32B; do
  $PY experiments/code/run_arms.py --models $M --outdir experiments/results/verda3_t1024 "${C[@]}" \
     --max-new-tokens 1024 --suffix _t1024 --job adversarial:exclusive:0,1,3,4 --job decoy:exclusive:1,3
done
echo "ALL_DONE_ffr"
